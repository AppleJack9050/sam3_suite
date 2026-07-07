#!/usr/bin/env python3
"""3-way confound-free comparison on the shared reconstructed foreground.

For each test view, FG = render>thr for each of {prompt, src_variant, new_variant};
score every render against the ORIGINAL unmasked GT on the COMMON foreground all three
reconstruct (so the eval pixels are identical across variants). Also reports each
variant's naive PSNR (vs its own masked GT) and the pairwise (variant n prompt) fair
PSNR for direct comparison with the prior IMPROVEMENTS table.

Usage: 11_fair3.py <new_variant> <src_variant> <scene...>
"""
from __future__ import annotations
import json, sys
import numpy as np
from pathlib import Path
from PIL import Image

WORK = Path("/mnt/windows/sam3_cmp_data/work")
DATA = Path("/mnt/windows/sam3_cmp_data/datasets")
THR = 8 / 255.0
NEW, SRC = sys.argv[1], sys.argv[2]
SCENES = sys.argv[3:]


def rgb(p, size=None):
    im = Image.open(p).convert("RGB")
    if size and im.size != size:
        im = im.resize(size, Image.LANCZOS)
    return np.asarray(im).astype(np.float32) / 255.0


def fg(a):
    return a.max(axis=2) > THR


def mpsnr(a, b, m):
    mm = m[..., None]; n = float(mm.sum()) * 3.0
    if n < 3: return None
    mse = float((((a - b) ** 2) * mm).sum() / n)
    return 99.0 if mse <= 1e-12 else float(10.0 * np.log10(1.0 / mse))


def naive(scene, variant):
    p = WORK / f"runs/{scene}__{variant}/metrics.json"
    return json.loads(p.read_text()).get("psnr") if p.exists() else None


def src_gt(scene, stem, size):
    d = DATA / scene / "images"
    for ext in (".JPG", ".jpg", ".png", ".jpeg"):
        c = d / f"{stem}{ext}"
        if c.exists():
            return rgb(c, size)
    return None


variants = [("prompt", "prompt"), (SRC, SRC), (NEW, NEW)]
print(f"3-way fair PSNR (shared reconstructed FG vs TRUE GT)   prompt | {SRC} | {NEW}\n")
hdr = f"{'scene':9}{'used':>6} | " + " | ".join(f"{lbl:>20}" for lbl, _ in variants)
print(hdr); print("-" * len(hdr))
agg = {lbl: [] for lbl, _ in variants}
pair = {lbl: [] for lbl, _ in variants}  # variant vs prompt on pairwise intersection
for s in SCENES:
    split = json.loads((WORK / f"runs/{s}__{NEW}/split.json").read_text())
    rdirs = {lbl: WORK / f"runs/{s}__{v}/renders/test" for lbl, v in variants}
    used = 0
    scene_psnr = {lbl: [] for lbl, _ in variants}
    for name in split["test"]:
        st = Path(name).stem
        paths = {lbl: d / f"{st}.png" for lbl, d in rdirs.items()}
        if not all(p.exists() for p in paths.values()):
            continue
        imgs = {lbl: rgb(paths[lbl]) for lbl, _ in variants}
        size = Image.open(paths["prompt"]).size
        gt = src_gt(s, st, size)
        if gt is None:
            continue
        common = np.ones(imgs["prompt"].shape[:2], dtype=bool)
        for lbl, _ in variants:
            common &= fg(imgs[lbl])
        if common.mean() < 0.005:
            continue
        used += 1
        for lbl, _ in variants:
            v = mpsnr(imgs[lbl], gt, common)
            if v is not None:
                scene_psnr[lbl].append(v)
        # pairwise vs prompt
        pfg = fg(imgs["prompt"])
        for lbl, _ in variants:
            if lbl == "prompt":
                continue
            pm = pfg & fg(imgs[lbl])
            if pm.mean() >= 0.005:
                vp = mpsnr(imgs[lbl], gt, pm)
                vq = mpsnr(imgs["prompt"], gt, pm)
                if vp is not None and vq is not None:
                    pair[lbl].append((vp, vq))
    row = f"{s:9}{used:>6} | "
    cells = []
    for lbl, _ in variants:
        m = float(np.mean(scene_psnr[lbl])) if scene_psnr[lbl] else float("nan")
        agg[lbl].extend(scene_psnr[lbl])
        nv = naive(s, lbl)
        cells.append(f"{m:6.2f} (naive {nv:5.2f})" if nv else f"{m:6.2f}")
    print(row + " | ".join(f"{c:>20}" for c in cells))

print("-" * len(hdr))
mrow = f"{'MEAN':9}{'':>6} | "
print(mrow + " | ".join(f"{np.mean(agg[lbl]):6.2f}{'':>13}" if agg[lbl] else f"{'nan':>20}"
                        for lbl, _ in variants))
print()
for lbl in (SRC, NEW):
    if pair[lbl]:
        arr = np.array(pair[lbl])
        print(f"pairwise fair (on {lbl}∩prompt):  {lbl} {arr[:,0].mean():.2f}  vs  "
              f"prompt {arr[:,1].mean():.2f}   (delta {arr[:,0].mean()-arr[:,1].mean():+.2f} dB)")
