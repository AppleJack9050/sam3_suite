#!/usr/bin/env bash
# End-to-end: download -> mask (all scenes, both repos + baseline) -> train/eval -> aggregate.
# Masking is done for all scenes first, then all training, to avoid SAM3<->gsplat reload thrash.
# Everything is idempotent, so re-running resumes where it left off.
#
# Examples:
#   ./run_all.sh                                  # full Fast-preset sweep
#   IMG_CAP=8 ITERS=500 DOWNSAMPLE=16 USE_LLM=0 SCENES=bonsai ./run_all.sh   # quick dry run
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/config.sh"

# 1) datasets
bash "$HERE/01_download_datasets.sh"

# 2) masking — runs 02_mask.py in the sam3 env (has PIL+numpy); it shells out to each
#    repo's own env for the actual SAM3 inference.
MASK_PY="$(envpy "$ENV_PROMPT")"
for s in $SCENES; do
  prompt="${SCENE_PROMPT[$s]:-}"
  src="$DATASET_ROOT/$s"
  if [ -z "$prompt" ]; then echo "[run] no prompt configured for '$s', skipping"; continue; fi
  if [ ! -f "$src/sparse/0/cameras.bin" ]; then echo "[run] '$s' missing sparse/0, skipping"; continue; fi
  llm_flag=(); [ "$USE_LLM" = "1" ] && llm_flag=(--use-llm)
  cap_flag=(); [ "${IMG_CAP:-0}" -gt 0 ] && cap_flag=(--img-cap "$IMG_CAP")
  force_flag=(); [ "${FORCE_MASK:-0}" = "1" ] && force_flag=(--force)
  echo "[run] ===== masking $s (prompt='$prompt') ====="
  "$MASK_PY" "$HERE/02_mask.py" \
    --scene "$s" --prompt "$prompt" --src "$src" --work "$WORK_ROOT" \
    --repos "$(all_variants | tr '\n' ' ')" \
    --max-retries "$MAX_RETRIES" \
    "${cap_flag[@]}" "${llm_flag[@]}" "${force_flag[@]}" \
    --prompt-bin "$ENVS_DIR/$ENV_PROMPT/bin/sam3-extract" \
    --agent-py "$(envpy "$ENV_AGENT")" \
    --agent-repo "$SAM3_AGENT_REPO" \
    --envpy-base "$MASK_PY" \
    --split-colmap "$SPLIT_COLMAP"
done

# 3) train + render + eval
bash "$HERE/03_train_eval.sh"

# 4) aggregate into results/comparison.{csv,md}
"$(envpy "$ENV_GS")" "$HERE/04_aggregate.py"
echo "[run] ALL DONE — see $CMP_ROOT/results/comparison.md"
