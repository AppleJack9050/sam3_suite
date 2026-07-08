#!/usr/bin/env bash
# One-time setup: build the `sam3-agent` conda env.
# sam3_prompt already lives in env `sam3`; gsplat_eval in env `gsplat`.
# sam3_agent needs the facebookresearch/sam3 package + numpy<2, so we clone the
# proven `sam3` env (reuses its torch-nightly cu128 / Blackwell wheels, no multi-GB
# torch re-download) and add the agent-only dependencies.
set -euo pipefail
source "$(dirname "$0")/config.sh"

if conda env list | grep -qE "envs/${ENV_AGENT}$"; then
  echo "[setup] env $ENV_AGENT already exists"
else
  echo "[setup] cloning $ENV_PROMPT -> $ENV_AGENT (reuses torch nightly)"
  conda create -y -n "$ENV_AGENT" --clone "$ENV_PROMPT"
fi

echo "[setup] installing core agent deps into $ENV_AGENT"
conda run -n "$ENV_AGENT" python -m pip install --no-input \
  "numpy<2" "opencv-python==4.10.0.84" Pillow "pydantic>=2" \
  einops hydra-core pycocotools psutil timm ftfy regex matplotlib scipy \
  "claude-agent-sdk>=0.2"

echo "[setup] installing best-effort video deps (sam3 may not need them at import)"
conda run -n "$ENV_AGENT" python -m pip install --no-input av decord python-multipart || \
  echo "[setup] WARN: av/decord install failed (continuing)"

if conda run -n "$ENV_AGENT" python -c "import sam3" 2>/dev/null; then
  echo "[setup] facebookresearch/sam3 already importable"
else
  echo "[setup] installing facebookresearch/sam3 from git"
  conda run -n "$ENV_AGENT" python -m pip install --no-input \
    "git+https://github.com/facebookresearch/sam3.git"
fi

echo "[setup] ===== verification ====="
conda run -n "$ENV_AGENT" python - <<'PY'
import torch, numpy, cv2
print("agent env: torch", torch.__version__, "cuda", torch.cuda.is_available(), "numpy", numpy.__version__, "cv2", cv2.__version__)
import sam3
from sam3 import build_sam3_image_model            # noqa: F401
from sam3.model.sam3_image_processor import Sam3Processor  # noqa: F401
print("agent env: facebookresearch/sam3 import OK")
PY
conda run -n "$ENV_PROMPT" python -c "import torch,transformers; print('prompt env OK: torch', torch.__version__)"
conda run -n "$ENV_GS" python -c "import gsplat,gsplat_eval; print('gsplat env OK:', gsplat.__version__)"
echo "[setup] DONE"
