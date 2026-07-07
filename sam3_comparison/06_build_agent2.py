#!/usr/bin/env python3
"""Improved agent variant ('agent2'): apply sam3_agent's BINARY mask to the NATIVE-res
original image with a hard edge — instead of upscaling its 2048-px masked image (which
softens kept pixels and creates gray edge halos that wreck 3DGS multi-view consistency).

This mirrors exactly how sam3_prompt outputs (native, hard-edged), so both repos are
consumed by the same rule. Reuses existing _raw/<stem>_mask.png sidecars — no SAM3 re-run.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image

WORK = Path("/mnt/windows/sam3_cmp_data/work")
DATA = Path("/mnt/windows/sam3_cmp_data/datasets")
SCENES = sys.argv[1:] or ["bicycle", "garden", "stump", "bonsai", "kitchen"]

for s in SCENES:
    src_images = DATA / s / "images"
    raw = WORK / f"{s}__agent/_raw"
    out_dir = WORK / f"{s}__agent2"
    img_out = out_dir / "images"
    img_out.mkdir(parents=True, exist_ok=True)
    for p in img_out.iterdir():
        p.unlink()
    names = sorted(p.name for p in src_images.iterdir() if p.is_file())
    covs, missing = [], 0
    for n in names:
        stem = Path(n).stem
        src = Image.open(src_images / n).convert("RGB")
        W, H = src.size
        mpath = raw / f"{stem}_mask.png"
        if not mpath.exists():
            missing += 1
            Image.new("RGB", (W, H), (0, 0, 0)).save(img_out / n)
            covs.append(0.0)
            continue
        m = Image.open(mpath).convert("L").resize((W, H), Image.BILINEAR)
        mask = np.asarray(m) > 127                       # hard edge at native res
        arr = np.asarray(src).copy()
        arr[~mask] = 0                                   # black out background, keep true pixels
        ext = Path(n).suffix.lower()
        im = Image.fromarray(arr)
        if ext in (".jpg", ".jpeg"):
            im.save(img_out / n, format="JPEG", quality=95)
        else:
            im.save(img_out / n)
        covs.append(float(mask.mean()))
    # symlink shared sparse (full model)
    link = out_dir / "sparse"
    if link.is_symlink():
        link.unlink()
    elif link.exists():
        import shutil; shutil.rmtree(link)
    link.symlink_to(DATA / s / "sparse", target_is_directory=True)
    stats = {"scene": s, "repo": "agent2", "n_images": len(names), "n_missing": missing,
             "mean_coverage": float(np.mean(covs)),
             "note": "agent binary mask applied to native-res original, hard edge"}
    (out_dir / "mask_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"{s}/agent2: {len(names)} imgs, missing={missing}, mean_coverage={stats['mean_coverage']:.3f}")
print("done")
