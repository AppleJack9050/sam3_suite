#!/usr/bin/env bash
# Train + render + eval each (scene, variant) with gsplat_eval. Sequential (1 GPU).
# Reuses the shared sparse/0 (no COLMAP). Idempotent: skips runs whose metrics.json exists.
set -euo pipefail
source "$(dirname "$0")/config.sh"

GS_PY="$(envpy "$ENV_GS")"
[ -x "$GS_PY" ] || { echo "error: gsplat python not found at $GS_PY"; exit 1; }

for s in $SCENES; do
  for v in $(all_variants); do
    data="$(variant_data_dir "$s" "$v")"
    out="$(variant_run_dir "$s" "$v")"
    if [ ! -d "$data/images" ]; then
      echo "[train] SKIP $s/$v: no masked data at $data"; continue
    fi
    if [ -f "$out/metrics.json" ] && [ "${FORCE:-0}" != "1" ]; then
      echo "[train] $s/$v: metrics.json exists, skipping"; continue
    fi
    echo "[train] ================= $s / $v ================="
    "$GS_PY" -m gsplat_eval.cli run \
      --data "$data" --output "$out" \
      --iters "$ITERS" --downsample "$DOWNSAMPLE" \
      --strategy "$STRATEGY" --test-every "$TEST_EVERY"
  done
done
echo "[train] DONE"
