#!/usr/bin/env python3
"""Build agent6: anti-under-segmentation recipe on the low-IoU scenes.

Diagnosis: --include-top-k 1 drops the non-top parts of multi-part objects (bicycle
wheels, stump roots, bonsai foliage/pot), so the agent keeps 17-26% less object than
prompt on bicycle/stump/bonsai -> loses PSNR + fair PSNR there. Fix: keep more
detections (top-k 3) AND keep all connected components (don't drop disconnected parts),
while retaining full-res + the dilate-8 superset edge.

Recipe: --mode include --preserve <obj> --include-top-k 3 --keep-all-components
        --full-res --dilate 8 --max-retries 0

Usage: 13_build_agent6.py <topk> <scene...>
"""
from __future__ import annotations
import json, shutil, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image

DATA = Path("/mnt/windows/sam3_cmp_data/datasets")
WORK = Path("/mnt/windows/sam3_cmp_data/work")
AGENT_PY = "/home/otter77/miniconda3/envs/sam3-agent/bin/python"
AGENT_REPO = "/home/otter77/git_project/sam3_agent"
PROMPTS = {"bicycle": "bicycle", "garden": "table", "stump": "tree stump",
           "bonsai": "bonsai", "kitchen": "lego excavator"}
IMG_EXT = {".jpg", ".jpeg", ".png"}

topk = sys.argv[1]
scenes = sys.argv[2:]
variant = "agent6"

for s in scenes:
    src = DATA / s / "images"
    names = sorted(p.name for p in src.iterdir() if p.suffix.lower() in IMG_EXT)
    out = WORK / f"{s}__{variant}"; raw = out / "_raw"; raw.mkdir(parents=True, exist_ok=True)
    manifest = out / "_manifest.jsonl"
    with manifest.open("w") as f:
        for n in names:
            f.write(json.dumps({"input": str(src / n), "output": str(raw / Path(n).stem)}) + "\n")
    cmd = [AGENT_PY, "-m", "sam3_agent", "--batch", str(manifest),
           "--mode", "include", "--preserve", PROMPTS[s],
           "--include-top-k", str(topk), "--keep-all-components",
           "--full-res", "--dilate", "8", "--max-retries", "0",
           "--format", "png", "--device", "cuda"]
    print(f"[{variant}] masking {s} (top-k={topk}, keep-all-components)", flush=True)
    subprocess.run(cmd, cwd=AGENT_REPO, check=False)

    img_out = out / "images"; img_out.mkdir(exist_ok=True)
    for p in img_out.iterdir(): p.unlink()
    covs, missing = [], 0
    for n in names:
        stem = Path(n).stem; W, H = Image.open(src / n).size
        mp = raw / f"{stem}.png"; dest = img_out / n
        if mp.exists():
            im = Image.open(mp).convert("RGB")
            if im.size != (W, H): im = im.resize((W, H), Image.LANCZOS)
            im.save(dest)
            covs.append(float((np.asarray(im).max(2) > 8).mean()))
        else:
            missing += 1; Image.new("RGB", (W, H), (0, 0, 0)).save(dest); covs.append(0.0)
    link = out / "sparse"
    if link.is_symlink(): link.unlink()
    elif link.exists(): shutil.rmtree(link)
    link.symlink_to(DATA / s / "sparse", target_is_directory=True)
    (out / "mask_stats.json").write_text(json.dumps(
        {"scene": s, "repo": variant, "topk": topk, "keep_all_components": True,
         "dilate_px": 8, "n_images": len(names), "n_missing": missing,
         "mean_coverage": float(np.mean(covs))}, indent=2))
    print(f"[{variant}] {s}: {len(names)} imgs, missing={missing}, cov={np.mean(covs):.3f}", flush=True)
print(f"[{variant}] build done")
