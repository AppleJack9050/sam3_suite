#!/usr/bin/env python3
"""Build a dilated-superset variant from an existing agent run's mask sidecars.

Hypothesis: the residual fair-metric gap (agent render of the shared foreground is
darker/blurrier than prompt's, despite MORE faithful input pixels) is caused by
multi-view mask inconsistency at the boundary + edge-darkening from the downsample-8
LANCZOS blend of the black background into foreground edges. Both are fixed by making
the keep-mask a slightly DILATED, consistent superset: every shared-foreground 3D
point is then kept in all views (never averaged toward black), and the FG/black blend
boundary sits outside the scored interior.

Reuses the source run's native-res `_mask.png` sidecars -> NO SAM3/GPU pass needed.

Usage: 10_build_dilated.py <new_variant> <src_variant> <dilate_px> <scene...>
e.g.   10_build_dilated.py agent4 agent3 16 garden stump
"""
from __future__ import annotations
import json, shutil, sys
from pathlib import Path
import numpy as np
import cv2
from PIL import Image

DATA = Path("/mnt/windows/sam3_cmp_data/datasets")
WORK = Path("/mnt/windows/sam3_cmp_data/work")
IMG_EXT = {".jpg", ".jpeg", ".png"}

new_variant, src_variant, dilate_px = sys.argv[1], sys.argv[2], int(sys.argv[3])
scenes = sys.argv[4:]
if not scenes:
    sys.exit("need at least one scene")

for s in scenes:
    src_imgs = DATA / s / "images"
    names = sorted(p.name for p in src_imgs.iterdir() if p.suffix.lower() in IMG_EXT)
    raw = WORK / f"{s}__{src_variant}" / "_raw"
    out = WORK / f"{s}__{new_variant}"
    img_out = out / "images"; img_out.mkdir(parents=True, exist_ok=True)
    for p in img_out.iterdir(): p.unlink()

    kernel = (cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
              if dilate_px > 0 else None)
    covs, missing = [], 0
    for n in names:
        stem = Path(n).stem
        mpath = raw / f"{stem}_mask.png"
        rgb = np.asarray(Image.open(src_imgs / n).convert("RGB"))
        H, W = rgb.shape[:2]
        dest = img_out / n
        if mpath.exists():
            m = np.asarray(Image.open(mpath).convert("L"))
            if m.shape != (H, W):
                m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
            mb = (m > 127).astype(np.uint8)
            if kernel is not None:
                mb = cv2.dilate(mb, kernel, iterations=1)
            masked = rgb * mb[..., None]
            Image.fromarray(masked).save(dest)
            covs.append(float(mb.mean()))
        else:
            missing += 1
            Image.new("RGB", (W, H), (0, 0, 0)).save(dest)
            covs.append(0.0)

    link = out / "sparse"
    if link.is_symlink(): link.unlink()
    elif link.exists(): shutil.rmtree(link)
    link.symlink_to(DATA / s / "sparse", target_is_directory=True)
    (out / "mask_stats.json").write_text(json.dumps(
        {"scene": s, "repo": new_variant, "src_variant": src_variant,
         "dilate_px": dilate_px, "n_images": len(names), "n_missing": missing,
         "mean_coverage": float(np.mean(covs))}, indent=2))
    print(f"[{new_variant}] {s}: {len(names)} imgs, missing={missing}, "
          f"dilate={dilate_px}px, cov={np.mean(covs):.3f}", flush=True)
print(f"[{new_variant}] build done")
