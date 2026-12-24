#!/bin/bash
#BSUB -J mindrec_train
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
: "${CONFIG:?Set CONFIG=configs/<exp>.yaml before submitting}"

export UV_NO_SYNC=1 UV_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
job_tag="${LSB_JOBNAME:-local}_${LSB_JOBID:-0}"
mkdir -p "logs/jobs/$job_tag"
printf 'job=%s host=%s devices=%s config=%s\n' \
  "$job_tag" "$(hostname)" "${CUDA_VISIBLE_DEVICES:-unset}" "$CONFIG"

# shellcheck disable=SC2086
.venv/bin/python -u -m src.train --config "$CONFIG" ${EXTRA_ARGS:-} \
  2>&1 | tee "logs/jobs/$job_tag/train.log"
