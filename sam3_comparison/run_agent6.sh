#!/usr/bin/env bash
# agent6 = top-k 3 + keep-all-components + full-res + dilate 8, on the 3 low-IoU scenes.
# Re-runs SAM3 (GPU) then trains. Targets the under-segmentation that costs the agent
# bicycle/stump/bonsai. Background-friendly.
set -euo pipefail
cd /home/otter77/git_project/sam3_comparsion
AP=/home/otter77/miniconda3/envs/sam3-agent/bin/python
GS=/home/otter77/miniconda3/envs/gsplat/bin/python
W=/mnt/windows/sam3_cmp_data/work
LOG=$W/agent6_run.log
: > "$LOG"

echo "[agent6] === build (top-k 3, keep-all-components, dilate 8) ===" | tee -a "$LOG"
$AP 13_build_agent6.py 3 bicycle stump bonsai >>"$LOG" 2>&1

for s in bicycle stump bonsai; do
  echo "[agent6] === train $s ===" | tee -a "$LOG"
  $GS -m gsplat_eval.cli run \
    --data "$W/${s}__agent6" --output "$W/runs/${s}__agent6" \
    --iters 7000 --downsample 8 --strategy mcmc --test-every 8 >>"$LOG" 2>&1
done
echo "[agent6] ALL DONE" | tee -a "$LOG"
