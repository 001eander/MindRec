#!/bin/bash
#BSUB -J mindrec_probe
#BSUB -q gpu
#BSUB -n 1
#BSUB -gpu "num=1"
#BSUB -W 00:05
#BSUB -o logs/lsf/probe_%J.out
#BSUB -e logs/lsf/probe_%J.err

set -euo pipefail
cd "${LSB_SUBCWD:-$PWD}"
test -x .venv/bin/python || { echo "Missing .venv/bin/python" >&2; exit 2; }
export UV_NO_SYNC=1 UV_OFFLINE=1 HF_HUB_OFFLINE=1

printf 'host=%s devices=%s\n' "$(hostname)" "${CUDA_VISIBLE_DEVICES:-unset}"
.venv/bin/python - <<'PY'
import torch, transformers, peft
print("torch:", torch.__version__, "cuda_available:", torch.cuda.is_available())
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print("gpu:", props.name, "vram_gb:", round(props.total_memory / (1024**3), 2),
          "bf16_supported:", torch.cuda.is_bf16_supported())
    x = torch.randn(64, 64, device="cuda")
    y = x @ x.T
    print("cuda_matmul_ok:", float(y.sum().item()) == float(y.sum().item()))
print("transformers:", transformers.__version__, "peft:", peft.__version__)
PY
