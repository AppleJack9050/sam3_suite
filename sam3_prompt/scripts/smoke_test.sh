#!/usr/bin/env bash
# Quick smoke check: unit tests + CUDA sanity. End-to-end is manual (see README).
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_DIR"

echo "[smoke] tier 1: CPU pytest"
pytest -q tests/

echo "[smoke] tier 2: CUDA sanity"
python - <<'PY'
import torch
if not torch.cuda.is_available():
    print("  skip: CUDA not available")
    raise SystemExit(0)
cap = torch.cuda.get_device_capability(0)
x = torch.randn(1, 3, 64, 64, device="cuda")
y = (x * 2 + 1).sum().item()
assert y == y  # not NaN
print(f"  ok: cuda compute on sm_{cap[0]}{cap[1]}")
PY

echo "[smoke] tier 3: end-to-end is manual — see README.md"
