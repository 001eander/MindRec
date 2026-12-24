#!/bin/bash
#BSUB -J mindrec_batch
#BSUB -q gpu
#BSUB -n 1
#BSUB -gpu "num=1"
#BSUB -R "select[hname!=gpu09&&hname!=gpu10]"
#BSUB -W 04:00
#BSUB -o logs/lsf/%J.out
#BSUB -e logs/lsf/%J.err

set -euo pipefail
cd "${LSB_SUBCWD:-$PWD}"
test -x .venv/bin/python || { echo "Missing .venv/bin/python" >&2; exit 2; }
: "${CMD_FILE:?Set CMD_FILE=<path> containing one python command per line}"
test -f "$CMD_FILE" || { echo "Missing CMD_FILE=$CMD_FILE" >&2; exit 2; }

export UV_NO_SYNC=1 UV_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
job_tag="${LSB_JOBNAME:-batch}_${LSB_JOBID:-0}"
mkdir -p "logs/jobs/$job_tag"
printf 'job=%s host=%s devices=%s cmd_file=%s\n' \
  "$job_tag" "$(hostname)" "${CUDA_VISIBLE_DEVICES:-unset}" "$CMD_FILE"

idx=0
while IFS= read -r line || [[ -n "$line" ]]; do
  [[ -z "$line" || "$line" =~ ^[[:space:]]*# ]] && continue
  idx=$((idx + 1))
  printf '\n===== [%d] %s =====\n' "$idx" "$line" | tee -a "logs/jobs/$job_tag/batch.log"
  bash -lc "$line" 2>&1 | tee -a "logs/jobs/$job_tag/batch.log"
done < "$CMD_FILE"
