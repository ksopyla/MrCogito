#!/bin/bash
# Launch one training node. It clones BRANCH over HTTPS, runs `uv sync`, then runs JOB (a script path inside the
# repo, run with bash from the repo root) in a tmux session "job", logging to /opt/dlami/nvme/job.log and S3.
# Safety: the node powers itself off after MAX_HOURS (shutdown behaviour = terminate), so a forgotten node costs at
# most MAX_HOURS × price. JOB should end with `sudo shutdown -h now` (infra/aws/node_run.sh does) to stop billing.
#
# Usage: bash infra/aws/launch.sh NAME MAX_HOURS JOB [BRANCH] [INSTANCE_TYPE]
#   e.g. bash infra/aws/launch.sh e33n-smoke 2 infra/aws/jobs/smoke.sh e33n-lsa-testbed
# MC_SPOT=1: a spot (interruptible) node, about half the on-demand price; AWS may take it back with 2 min notice
#   (the node then terminates). Use with jobs that keep their checkpoints in S3 and resume on relaunch
#   (e33n_run.sh with E33N_CKPT_S3=1). The spend heartbeat uses the highest current spot price across the zones.
set -euo pipefail
source "$(dirname "$0")/env.sh"

NAME="$1"; MAX_HOURS="$2"; JOB="$3"; BRANCH="${4:-e33n-lsa-testbed}"; TYPE="${5:-$MC_INSTANCE_TYPE}"

# on-demand Linux us-east-1 prices, checked 2026-11-04 (p5, c7i) and 2026-11-06 (g6e)
case "$TYPE" in p5.4xlarge) PRICE=6.88 ;; c7i.4xlarge) PRICE=0.714 ;; c7i.2xlarge) PRICE=0.357 ;;
  g6e.xlarge) PRICE=1.861 ;; g6e.2xlarge) PRICE=2.242 ;; g6e.12xlarge) PRICE=10.493 ;; *) PRICE=$MC_PRICE_PER_HOUR ;; esac
MARKET=()
if [ "${MC_SPOT:-0}" = 1 ]; then
  PRICE=$(aws ec2 describe-spot-price-history --instance-types "$TYPE" --product-descriptions Linux/UNIX \
    --start-time "$(date -u +%Y-%m-%dT%H:%M:%SZ)" --query 'max(SpotPriceHistory[].to_number(SpotPrice))' --output text)
  MARKET=(--instance-market-options 'MarketType=spot,SpotOptions={SpotInstanceType=one-time,InstanceInterruptionBehavior=terminate}')
  echo "spot $TYPE: up to \$$PRICE/h now"
fi

case "$TYPE" in
  p5.*|g7*|g6*|g5*) AMI_PARAM=/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id ;;
  *)            AMI_PARAM=/aws/service/canonical/ubuntu/server/22.04/stable/current/amd64/hvm/ebs-gp2/ami-id ;;
esac
AMI=$(aws ssm get-parameter --name "$AMI_PARAM" --query Parameter.Value --output text)
VPC=$(aws ec2 describe-vpcs --filters Name=is-default,Values=true --query 'Vpcs[0].VpcId' --output text)
SG=$(aws ec2 describe-security-groups --filters "Name=group-name,Values=${MC_SG}" "Name=vpc-id,Values=${VPC}" \
  --query 'SecurityGroups[0].GroupId' --output text)
# MC_NODES=N (2026-12-20, E42): N nodes for ONE job (multi-node data parallel), launched together in one zone (all or
# none), each also in the cluster group that lets the job's nodes reach each other (nothing else); node_run.sh pairs
# them through S3 (coord/<pair id>/) and gives each its rank. Default 1: exactly the single-node launch.
NODES="${MC_NODES:-1}"
SGIDS="$SG"; PAIR=""
if [ "$NODES" -gt 1 ]; then
  SG2=$(aws ec2 describe-security-groups --filters "Name=group-name,Values=${MC_SG_CLUSTER:-mrcogito-train-cluster}" \
    "Name=vpc-id,Values=${VPC}" --query 'SecurityGroups[0].GroupId' --output text)
  [ "$SG2" = "None" ] && { echo "MC_NODES=$NODES: no '${MC_SG_CLUSTER:-mrcogito-train-cluster}' security group"; exit 3; }
  SGIDS="$SG $SG2"; PAIR="${NAME}-$(date -u +%Y%m%dT%H%M%S)"
fi

USERDATA=$(mktemp)
cat > "$USERDATA" <<EOF
#!/bin/bash
# hard stop: power off (= terminate) after ${MAX_HOURS} h whatever the job does
shutdown -h +$((MAX_HOURS * 60)) "max lifetime reached" || true
export HOME=/home/ubuntu
DISK=/opt/dlami/nvme
if [ ! -d \$DISK ]; then
  DEV=\$(lsblk -dpno NAME,MODEL | grep -i "Instance Storage" | head -1 | cut -d' ' -f1)
  mkdir -p \$DISK
  if [ -n "\$DEV" ]; then mkfs.ext4 -q -F \$DEV && mount \$DEV \$DISK; fi
fi
chown ubuntu:ubuntu \$DISK
if ! command -v aws >/dev/null; then   # stock Ubuntu (CPU nodes) has no AWS CLI; the Deep Learning AMI does
  apt-get update -qq && apt-get install -y -qq unzip >/dev/null
  curl -sSL https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip -o /tmp/awscli.zip
  unzip -q /tmp/awscli.zip -d /tmp && /tmp/aws/install
fi
echo "MC_BUCKET=${MC_BUCKET}" > /etc/mrcogito.env
echo "export AWS_DEFAULT_REGION=${MC_BUCKET_REGION}" >> /etc/mrcogito.env
echo "MC_NAME=${NAME}" >> /etc/mrcogito.env
echo "MC_DISK=\$DISK" >> /etc/mrcogito.env
echo "MC_PRICE_PER_HOUR=@ZONE_PRICE@" >> /etc/mrcogito.env
echo "MC_NODES=${NODES}" >> /etc/mrcogito.env
echo "MC_PAIR_ID=${PAIR}" >> /etc/mrcogito.env
sudo -u ubuntu bash -lc '
  set -e
  command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH=\$HOME/.local/bin:\$PATH
  cd /opt/dlami/nvme
  git clone --branch ${BRANCH} --single-branch ${MC_REPO_URL} MrCogito
  cd MrCogito
  tmux new-session -d -s job "bash infra/aws/node_run.sh ${JOB} 2>&1 | tee -a /opt/dlami/nvme/job.log"
'
EOF

# H100 capacity differs per zone: try each zone that offers TYPE in this region, in turn (MC_ZONES overrides)
ZONES="${MC_ZONES:-$(aws ec2 describe-instance-type-offerings --location-type availability-zone \
  --filters "Name=instance-type,Values=$TYPE" --query 'InstanceTypeOfferings[].Location' --output text)}"
# spot: cheapest zone first (2026-12-05: the fixed order put the 100B run in us-east-1b at $8.55/h while us-east-1c
# was $6.24/h for the same g6e.12xlarge, steady over three days)
if [ "${MC_SPOT:-0}" = 1 ] && [ -z "${MC_ZONES:-}" ]; then
  SPOTS=$(aws ec2 describe-spot-price-history --instance-types "$TYPE" --product-descriptions Linux/UNIX \
    --start-time "$(date -u +%Y-%m-%dT%H:%M:%SZ)" --query 'SpotPriceHistory[].[SpotPrice,AvailabilityZone]' \
    --output text | sort -n)
  BYPRICE=$(echo "$SPOTS" | awk '{print $2}' | tr '\n' ' ')
  for AZ in $ZONES; do case " $BYPRICE " in *" $AZ "*) ;; *) BYPRICE="$BYPRICE $AZ" ;; esac; done
  ZONES="$BYPRICE"
  echo "spot zones, cheapest first: $ZONES"
fi
# an on-demand launch has no market options: an empty array under set -u needs the +-guard on macOS bash 3.2
# (2026-11-08: "MARKET[@]: unbound variable" before any request reached AWS); each try gets a fresh error file
ID=""; ERR=$(mktemp); UD=$(mktemp)
for AZ in $ZONES; do
  : > "$ERR"
  # the spend heartbeat prices the node at its own zone's spot price (2026-12-20: the highest price across the zones,
  # $38.5/h against the $20.0 - 24.9 the p5.48xlarge nodes paid, counted E42's $4,000 cap about 1.6x too fast);
  # on demand, or a zone without a quote: PRICE as above (keep_running.sh's launch check keeps the highest price)
  ZP=$(echo "${SPOTS:-}" | awk -v z="$AZ" '$2 == z {print $1; exit}')
  sed "s/@ZONE_PRICE@/${ZP:-$PRICE}/" "$USERDATA" > "$UD"
  SUBNET=$(aws ec2 describe-subnets --filters Name=default-for-az,Values=true "Name=availability-zone,Values=$AZ" \
    --query 'Subnets[0].SubnetId' --output text)
  [ "$SUBNET" = "None" ] && continue
  if ID=$(aws ec2 run-instances --image-id "$AMI" --instance-type "$TYPE" --key-name "$MC_KEY" \
    --subnet-id "$SUBNET" --security-group-ids $SGIDS --count "$NODES" --iam-instance-profile "Name=${MC_ROLE}" \
    --instance-initiated-shutdown-behavior terminate ${MARKET[@]+"${MARKET[@]}"} \
    --block-device-mappings "DeviceName=/dev/sda1,Ebs={VolumeSize=${MC_ROOT_GB},VolumeType=gp3,DeleteOnTermination=true}" \
    --metadata-options "HttpTokens=required,HttpEndpoint=enabled" \
    --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=${NAME}},{Key=Project,Value=${MC_PROJECT_TAG}},{Key=MaxHours,Value=${MAX_HOURS}}]" \
    --user-data "file://${UD}" --query 'Instances[].InstanceId' --output text 2>"$ERR"); then
    break
  fi
  echo "no $TYPE in $AZ: $(grep -oE '\(([A-Za-z]+)\)' "$ERR" | head -1)"
  ID=""
done
rm -f "$USERDATA" "$ERR" "$UD"
[ -z "$ID" ] && { echo "no capacity in any zone; try again later"; exit 2; }
echo "launched $NAME = $ID ($TYPE in $AZ at \$${ZP:-$PRICE}/h, max ${MAX_HOURS} h ≈ \$$(python3 -c "print(f'{$MAX_HOURS*${ZP:-$PRICE}:.0f}')"))"
aws ec2 wait instance-running --instance-ids $ID
IP=$(aws ec2 describe-instances --instance-ids $ID --query 'Reservations[].Instances[].PublicIpAddress' --output text)
echo "running at $IP — ssh -i $MC_KEY_FILE ubuntu@$IP ; tmux attach -t job"
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) launch $NAME $ID $TYPE${MARKET[*]+${MARKET[*]:+ spot}} max ${MAX_HOURS}h job ${JOB} branch ${BRANCH}" >> "$(dirname "$0")/runs.log"
