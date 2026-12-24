#!/bin/bash
# Speed workbench on one GPU node (2026-12-24, author: "You can use the Odra and AWS machines, your cost cap is
# $2000"): the long-session inference work of branch claude/tree-infer-speed-5eed49, driven over ssh.
#   bash infra/aws/launch.sh speed-h100 12 infra/aws/jobs/speed_bench_node.sh claude/tree-infer-speed-5eed49 p5.4xlarge
# 1. Fetches the 141.5M checkpoint that Odra calls ckpt_C2rep50 (S3: the c2repcool50B run's long/final; its S3
#    multipart checksum 631a09c7…-68 equals Odra's file, checked 2026-12-24) and the far-recall texts (data/m21mix_xl1,
#    the five *_val_000000.bin, md5 equal to Odra's), checks both, lists the tools (driver, nsys, ncu, torch, triton).
# 2. Writes $MC_DISK/speed/ready, then stays up while a process uses the GPU or $MC_DISK/speed/keep was touched in
#    the last IDLE minutes (default 40), copying $MC_DISK/speed/out to s3://BUCKET/runs/speed/<node>/ every 5 min.
#    Then it ends; node_run.sh copies the log and powers the node off.
set -uo pipefail
source /etc/mrcogito.env
export PATH="$HOME/.local/bin:$PATH"
W=$MC_DISK/speed; mkdir -p "$W/ck/C2rep50" "$W/mix_xl1" "$W/out"
OUT="s3://$MC_BUCKET/runs/speed/$MC_NAME"
IDLE=${IDLE:-40}
log() { echo "[speed $(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$W/out/node.log"; }

R="s3://$MC_BUCKET/runs/e41/e33n_m120t_tree_xl_scan_rr_testread40_muon0.003-c2repcool50B_tok8.0e9_seed42/long/perceiver_ar_perceiver_H896L3g1s9N128_20261216_202046_tree_xl_scan_rr_testread40_m120t_long/final"
aws s3 sync --only-show-errors "$R/" "$W/ck/C2rep50/" --exclude "training_args.bin"
for s in arxiv books doab usgpo hansard; do
  aws s3 cp --only-show-errors "s3://$MC_BUCKET/data/m21mix_xl1/${s}_val_000000.bin" "$W/mix_xl1/"
done
etag=$(python3 - "$W/ck/C2rep50/model.safetensors" <<'EOF'
import hashlib, sys
f = open(sys.argv[1], "rb"); ds = []
while True:
    b = f.read(8 * 1024 * 1024)
    if not b:
        break
    ds.append(hashlib.md5(b).digest())
print(hashlib.md5(b"".join(ds)).hexdigest() + "-" + str(len(ds)))
EOF
)
[ "$etag" = "631a09c7da254ed573a0dee0a4062782-68" ] && log "checkpoint ok ($etag)" || log "CHECKPOINT DIFFERS: $etag"
(cd "$W/mix_xl1" && md5sum *.bin) > "$W/out/mix_md5.txt"
want="b5d069e656aaef1b51078a3b76eb0e13 44822b768628d1895bb6e4811e43089c 74261395bc825a722aab74f0eb2288c8 1306d441a530addafa8d6663ed8515af a733ac02d9b2a19729d5eb9272243602"
got=$(awk '{print $1}' "$W/out/mix_md5.txt" | sort | tr '\n' ' ')
[ "$(echo $want | tr ' ' '\n' | sort | tr '\n' ' ')" = "$got" ] && log "texts ok" || log "TEXTS DIFFER: $got"

{
  nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm,power.limit --format=csv,noheader
  nvidia-smi -q | grep -iE "CUDA Version|Persistence" | head -3
  for t in nsys ncu nvcc; do echo "$t: $(command -v $t || ls /usr/local/cuda*/bin/$t /opt/nvidia/nsight-*/*/bin/$t 2>/dev/null | head -1)"; done
  uv run python -c "import torch, triton, sys; print(sys.version.split()[0], 'torch', torch.__version__, 'cuda', torch.version.cuda, 'triton', triton.__version__, 'cudnn', torch.backends.cudnn.version())"
  nproc; free -g | head -2
} > "$W/out/tools.txt" 2>&1
log "tools: $(tr '\n' ' ' < "$W/out/tools.txt" | cut -c1-400)"
log "code $(git log --oneline -1 | cut -c1-70)"
touch "$W/ready" "$W/keep"

idle=0; n=0
while true; do
  sleep 60; n=$((n + 1))
  busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c .)
  recent=$(find "$W/keep" -mmin -"$IDLE" 2>/dev/null | grep -c .)
  if [ "$busy" -gt 0 ] || [ "$recent" -gt 0 ]; then idle=0; else idle=$((idle + 1)); fi
  (( n % 5 == 0 )) && aws s3 sync --only-show-errors "$W/out/" "$OUT/" || true
  if (( idle >= IDLE )); then log "idle for $IDLE min: ending"; break; fi
  [ -e "$W/stop" ] && { log "stop file: ending"; break; }
done
aws s3 sync --only-show-errors "$W/out/" "$OUT/" || true
log "done"
