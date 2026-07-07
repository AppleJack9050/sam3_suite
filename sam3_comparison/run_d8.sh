#!/usr/bin/env bash
# Build agent5 = fixed agent masks dilated +8px (the candidate sweet spot that may
# win BOTH naive and fair PSNR), then train all 5 scenes. Background-friendly.
set -euo pipefail
cd /home/otter77/git_project/sam3_comparsion
AP=/home/otter77/miniconda3/envs/sam3-agent/bin/python
GS=/home/otter77/miniconda3/envs/gsplat/bin/python
W=/mnt/windows/sam3_cmp_data/work
LOG=$W/agent5_run.log
: > "$LOG"

echo "[agent5] === build (dilate 8, reuse agent3 masks) ===" | tee -a "$LOG"
$AP 10_build_dilated.py agent5 agent3 8 bicycle garden stump bonsai kitchen >>"$LOG" 2>&1

for s in bicycle garden stump bonsai kitchen; do
  echo "[agent5] === train $s ===" | tee -a "$LOG"
  $GS -m gsplat_eval.cli run \
    --data "$W/${s}__agent5" --output "$W/runs/${s}__agent5" \
    --iters 7000 --downsample 8 --strategy mcmc --test-every 8 >>"$LOG" 2>&1
done
echo "[agent5] ALL DONE" | tee -a "$LOG"
