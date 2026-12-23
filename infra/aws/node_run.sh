#!/bin/bash
# Runs ON the training node (started by launch.sh's user data, inside tmux "job", from the repo root).
#  1. every 5 min: spend heartbeat to s3://BUCKET/spend/<instance-id>.json and the job log to s3://BUCKET/logs/<name>/;
#  2. uv sync; runs the job script given as $1;
#  3. final sync, then powers off (the instance terminates: shutdown behaviour = terminate).
# Set KEEP_ALIVE=1 in the job's environment file to skip the power-off (debugging only; MaxHours still applies).
set -uo pipefail
source /etc/mrcogito.env
export PATH="$HOME/.local/bin:$PATH"
export HF_HOME="$MC_DISK/hf" UV_CACHE_DIR="$MC_DISK/uv-cache" TMPDIR="$MC_DISK/tmp"
mkdir -p "$HF_HOME" "$UV_CACHE_DIR" "$TMPDIR"
JOB="$1"; shift   # the job script; any further words are its arguments (e.g. "jobs/e33n_run.sh e33n s30")
PRICE="${MC_PRICE_PER_HOUR:-6.88}"
TOKEN=$(curl -s -X PUT http://169.254.169.254/latest/api/token -H "X-aws-ec2-metadata-token-ttl-seconds: 21600")
md() { curl -s -H "X-aws-ec2-metadata-token: $TOKEN" "http://169.254.169.254/latest/meta-data/$1"; }
IID=$(md instance-id); ITYPE=$(md instance-type)
case "$ITYPE" in p5.4xlarge) PRICE=6.88 ;; c7i.4xlarge) PRICE=0.714 ;; c7i.2xlarge) PRICE=0.357 ;; esac
START=$(date -u +%s)
export MC_IID="$IID" MC_ITYPE="$ITYPE"

heartbeat() {
  local now hours
  now=$(date -u +%s)
  hours=$(python3 -c "print(round(($now-$START)/3600+0.05,3))")   # +3 min for boot before this script
  printf '{"name":"%s","id":"%s","type":"%s","start":%s,"now":%s,"hours":%s,"usd":%s,"job":"%s"}\n' \
    "$MC_NAME" "$IID" "$ITYPE" "$START" "$now" "$hours" "$(python3 -c "print(round($hours*$PRICE,2))")" "$JOB" \
    > "$MC_DISK/spend.json"
  aws s3 cp --only-show-errors "$MC_DISK/spend.json" "s3://$MC_BUCKET/spend/$IID.json" || true
  aws s3 cp --only-show-errors "$MC_DISK/job.log" "s3://$MC_BUCKET/logs/$MC_NAME/$LOGKEY" || true
}
# a multi-node job (launch.sh MC_NODES > 1): each node its own log (job_<instance>.log)
LOGKEY=job.log; [ "${MC_NODES:-1}" -gt 1 ] && LOGKEY="job_$IID.log"
( while true; do heartbeat; sleep 300; done ) &
HB=$!

echo "[node_run] $(date -u) $MC_NAME $IID $ITYPE job=$JOB"
if [ "${MC_NODES:-1}" -gt 1 ]; then
  # pair the job's nodes through S3: each writes its private address under coord/<pair id>/<instance>, waits for
  # all, and takes its rank from the sorted instance ids (rank 0's address is the rendezvous); 30 min at most
  C="s3://$MC_BUCKET/coord/$MC_PAIR_ID"
  md local-ipv4 | aws s3 cp --only-show-errors - "$C/$IID"
  for _ in $(seq 180); do
    [ "$(aws s3 ls "$C/" | wc -l)" -ge "$MC_NODES" ] && break; sleep 10
  done
  IDS=$(aws s3 ls "$C/" | awk '{print $4}' | sort)
  [ "$(echo "$IDS" | wc -l)" -ge "$MC_NODES" ] || { echo "[node_run] pairing failed: $IDS"; kill "$HB"; heartbeat; sudo shutdown -h now; exit 1; }
  export MC_NODES MC_PAIR_ID   # /etc/mrcogito.env sets them unexported; the job's own processes read them
  export MC_NODE_RANK=$(echo "$IDS" | grep -n "^$IID\$" | cut -d: -f1 | awk '{print $1 - 1}')
  export MC_MASTER_ADDR=$(aws s3 cp --only-show-errors "$C/$(echo "$IDS" | head -1)" -) MC_MASTER_PORT=29500
  # NCCL between the nodes over TCP on the primary interface (no EFA devices attached): many parallel flows, since a
  # single flow outside a cluster placement group is capped at 5 Gbps
  export NCCL_SOCKET_IFNAME=$(ip -o -4 route show to default | awk '{print $5}' | head -1)
  export NCCL_SOCKET_NTHREADS=8 NCCL_NSOCKS_PERTHREAD=4 GLOO_SOCKET_IFNAME=$NCCL_SOCKET_IFNAME
  # EFA devices attached (launch.sh MC_EFA=1): NCCL crosses the nodes through the AWS OFI plugin over libfabric's
  # efa provider with GPUDirect RDMA (the Deep Learning AMI installs both); the socket settings above then serve
  # only NCCL's bootstrap. NCCL's INIT/NET log names the transport ("Using network Libfabric" or "... Socket").
  if [ -d /sys/class/infiniband ] && [ -n "$(ls /sys/class/infiniband 2>/dev/null)" ]; then
    OFI=""; for d in /opt/amazon/ofi-nccl/lib /opt/amazon/ofi-nccl/lib64 /opt/aws-ofi-nccl/lib; do
      [ -d "$d" ] && { OFI=$d; break; }; done
    export FI_PROVIDER=efa FI_EFA_USE_DEVICE_RDMA=1 NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET
    export LD_LIBRARY_PATH="${OFI:+$OFI:}/opt/amazon/efa/lib:${LD_LIBRARY_PATH:-}"
    [ -n "$OFI" ] && [ -f "$OFI/libnccl-net-ofi.so" ] && export NCCL_NET_PLUGIN=ofi
    # AWS's NCCL buffer settings for P5 (larger NCCL buffers and network chunks)
    export NCCL_BUFFSIZE=8388608 NCCL_P2P_NET_CHUNKSIZE=524288
    echo "[node_run] EFA: $(ls /sys/class/infiniband | wc -l) devices, OFI plugin ${OFI:-NOT FOUND} ($(ls ${OFI:-/nonexistent} 2>/dev/null | grep -o 'libnccl-net[^ ]*' | tr '\n' ' '))"
    fi_info -p efa -t FI_EP_RDM 2>/dev/null | grep -m1 -E "provider|fabric" || /opt/amazon/efa/bin/fi_info -p efa 2>/dev/null | head -3
  fi
  echo "[node_run] node $MC_NODE_RANK of $MC_NODES (rendezvous $MC_MASTER_ADDR:$MC_MASTER_PORT, interface $NCCL_SOCKET_IFNAME)"
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
if grep -q '^# mc: no-sync' "$JOB"; then
  echo "[node_run] job asks for no uv sync (CPU-only job)"
else
  uv sync --frozen 2>&1 | tail -3 || uv sync 2>&1 | tail -3
fi
bash "$JOB" "$@"
RC=$?
echo "[node_run] $(date -u) job exit code $RC"
kill "$HB" 2>/dev/null
heartbeat
if [ "${KEEP_ALIVE:-0}" != "1" ] && [ ! -f "$MC_DISK/KEEP_ALIVE" ]; then
  echo "[node_run] powering off (instance terminates)"
  sudo shutdown -h now
fi
