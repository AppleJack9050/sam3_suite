#!/usr/bin/env bash
# Central config for the sam3_agent vs sam3_prompt COLMAP+3DGS comparison.
# Sourced by every other script. Override any value via the environment, e.g.
#   ITERS=1000 DOWNSAMPLE=16 IMG_CAP=20 SCENES="bonsai" ./run_all.sh
set -euo pipefail

# --- locations -------------------------------------------------------------
# In the sam3_suite monorepo, this file lives at <repo>/sam3_comparison/config.sh,
# with sam3_prompt/ and sam3_agent/ as sibling subfolders. Default CMP_ROOT to this
# script's own directory so paths resolve wherever the monorepo is cloned.
_CFG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CMP_ROOT="${CMP_ROOT:-$_CFG_DIR}"
export DATA_ROOT="${DATA_ROOT:-/mnt/windows/sam3_cmp_data}"
export DATASET_ROOT="${DATASET_ROOT:-$DATA_ROOT/datasets}"   # <scene>/images, <scene>/sparse/0
export WORK_ROOT="${WORK_ROOT:-$DATA_ROOT/work}"             # masked variants + runs/
export DOWNLOAD_DIR="${DOWNLOAD_DIR:-$DATA_ROOT/downloads}"
export LOG_DIR="${LOG_DIR:-$DATA_ROOT/logs}"
mkdir -p "$DATASET_ROOT" "$WORK_ROOT" "$DOWNLOAD_DIR" "$LOG_DIR" "$WORK_ROOT/runs"

# --- source repos ----------------------------------------------------------
# sam3_prompt and sam3_agent are now sibling subfolders in the sam3_suite monorepo.
export SAM3_PROMPT_REPO="${SAM3_PROMPT_REPO:-$CMP_ROOT/../sam3_prompt}"
export SAM3_AGENT_REPO="${SAM3_AGENT_REPO:-$CMP_ROOT/../sam3_agent}"
# gsplat_eval / colmap_split live outside this monorepo — override via env as needed.
export GSPLAT_REPO="${GSPLAT_REPO:-/home/otter77/git_project/gsplat_eval}"

# --- conda envs ------------------------------------------------------------
export CONDA_BASE="${CONDA_BASE:-$HOME/miniconda3}"
export ENVS_DIR="$CONDA_BASE/envs"
export ENV_PROMPT="${ENV_PROMPT:-sam3}"        # holds sam3_prompt (HF transformers SAM3)
export ENV_AGENT="${ENV_AGENT:-sam3-agent}"    # holds sam3_agent (facebookresearch/sam3)
export ENV_GS="${ENV_GS:-gsplat}"              # holds gsplat_eval
envpy() { echo "$ENVS_DIR/$1/bin/python"; }    # absolute python for a conda env
export SPLIT_COLMAP="${SPLIT_COLMAP:-/home/otter77/git_project/colmap_split/split_colmap.py}"

# --- scenes + matched object prompts --------------------------------------
# Mip-NeRF360 object-centric scenes (all ship COLMAP poses in sparse/0).
# Keep the named object, black out everything else; same prompt for both repos.
declare -gA SCENE_PROMPT=(
  [bicycle]="bicycle"
  [garden]="table"
  [stump]="tree stump"
  [bonsai]="bonsai"
  [kitchen]="lego excavator"
)
# Which scenes to actually process (space separated). Override with SCENES=...
export SCENES="${SCENES:-bicycle garden stump bonsai kitchen}"

# Which repos to compare. "baseline" = unmasked raw images (context only).
export REPOS="${REPOS:-agent prompt}"
export RUN_BASELINE="${RUN_BASELINE:-1}"       # 1 -> also train on raw images

# --- segmentation knobs ----------------------------------------------------
# NOTE: sam3_agent's LLM refinement fires on quality-check failures, which on these
# small-object 360 scenes happens on nearly every image (~1 min/image of Claude calls,
# ~18 h for the full sweep). So by default we run the agent in fast SINGLE-PASS mode
# (USE_LLM=0, MAX_RETRIES=0): one SAM3 include pass + postprocess, same cost as
# sam3_prompt — a fair, tractable comparison of the two repos' core masking pipelines.
# Set USE_LLM=1 (optionally MAX_RETRIES=2) to exercise the agentic path on a small SCENES/IMG_CAP subset.
export USE_LLM="${USE_LLM:-0}"                 # sam3_agent: 1 -> Claude prompt refinement (slow)
export MAX_RETRIES="${MAX_RETRIES:-0}"         # sam3_agent quality-retry budget (0 = single pass)
export IMG_CAP="${IMG_CAP:-0}"                 # 0 -> all images; >0 -> cap per scene (dry runs)

# --- gsplat speed preset ("Fast") -----------------------------------------
export ITERS="${ITERS:-7000}"
export DOWNSAMPLE="${DOWNSAMPLE:-8}"
export STRATEGY="${STRATEGY:-mcmc}"            # default | mcmc
export TEST_EVERY="${TEST_EVERY:-8}"

# --- helpers ---------------------------------------------------------------
# data dir that gsplat_eval consumes for a given (scene, repo)
variant_data_dir() { echo "$WORK_ROOT/${1}__${2}"; }
# output/run dir for a given (scene, repo)
variant_run_dir()  { echo "$WORK_ROOT/runs/${1}__${2}"; }
# expand the repo list including baseline if enabled
all_variants() {
  local v; for v in $REPOS; do echo "$v"; done
  [ "$RUN_BASELINE" = "1" ] && echo "baseline" || true
}

echo "[config] DATASET_ROOT=$DATASET_ROOT  WORK_ROOT=$WORK_ROOT" >&2
echo "[config] scenes: $SCENES | repos: $(all_variants | tr '\n' ' ')| preset: iters=$ITERS ds=$DOWNSAMPLE strat=$STRATEGY" >&2
