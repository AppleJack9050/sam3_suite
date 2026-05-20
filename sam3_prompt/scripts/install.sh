#!/usr/bin/env bash
# Install sam3_prompt into a fresh conda env tuned for RTX 5090 (sm_120).
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
ENV_NAME="${ENV_NAME:-sam3}"

cd "$REPO_DIR"

if ! command -v conda >/dev/null 2>&1; then
    echo "error: conda not found on PATH" >&2
    exit 1
fi

echo "[install] creating conda env '${ENV_NAME}' (python 3.11)..."
if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    echo "[install] env '${ENV_NAME}' already exists, reusing"
else
    conda create -n "$ENV_NAME" -y python=3.11
fi

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

echo "[install] installing PyTorch nightly cu128..."
pip install --pre --upgrade torch torchvision \
    --index-url https://download.pytorch.org/whl/nightly/cu128

echo "[install] verifying CUDA + sm_120..."
python - <<'PY'
import torch
assert torch.cuda.is_available(), "torch.cuda.is_available() is False"
cap = torch.cuda.get_device_capability(0)
print(f"  device: {torch.cuda.get_device_name(0)}  capability: sm_{cap[0]}{cap[1]}")
if cap != (12, 0):
    print(f"  warning: expected sm_120 (Blackwell), got sm_{cap[0]}{cap[1]} — non-RTX-5090 GPU?")
PY

echo "[install] installing remaining python deps..."
pip install "transformers>=4.58,<6" accelerate huggingface_hub pillow numpy opencv-python

echo "[install] installing LaMa (--no-deps to bypass over-restrictive numpy/pillow pins)..."
pip install --no-deps simple-lama-inpainting

echo "[install] installing sam3_prompt in editable mode..."
pip install -e .

echo "[install] config-only SAM 3 processor smoke test (does NOT download model weights)..."
python - <<'PY'
try:
    from transformers import Sam3Processor
except ImportError as e:
    print(f"  fail: transformers does not expose Sam3Processor: {e}")
    raise SystemExit(1)
try:
    Sam3Processor.from_pretrained("facebook/sam3")
    print("  ok: Sam3Processor config loaded (model weights NOT downloaded)")
except Exception as e:
    print(f"  note: could not load Sam3Processor config: {e}")
    print("  if this is a 401/403/gated error, run `huggingface-cli login`")
    print("  and accept the license at https://huggingface.co/facebook/sam3")
PY

echo
echo "[install] done. Next steps:"
echo "  conda activate ${ENV_NAME}"
echo "  huggingface-cli login    # one-time, license-gated"
echo "  sam3-remove --image your.jpg --prompt 'sky' --out your_no_sky.jpg"
