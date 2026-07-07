#!/usr/bin/env python3
"""Generalized confound-free comparison: <contender> vs prompt.

For each scene, score both renders against the ORIGINAL unmasked GT on the SHARED
(intersection) foreground both kept, excluding all-black/disjoint views. Also reads the
naive (own-mask GT) PSNR from each run's metrics.json for context.

Usage: 07_fair_compare.py [contender]      # contender defaults to 'agent2'
"""
from __future__ import annotations
import json, sys
import numpy as np
from pathlib import Path
from PIL import Image

WORK = Path("/mnt/windows/sam3_cmp_data/work")
DATA = Path("/mnt/windows/sam3_cmp_data/datasets")
SCENES = ["bicycle", "garden", "stump", "bonsai", "kitchen"]
THR = 8 / 255.0
MIN_FG_FRAC = 0.005
CONT = sys.argv[1] if len(sys.argv) > 1 else "agent2"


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


print(f"Contender = {CONT}  vs  prompt   (PSNR, fair = shared-FG vs TRUE GT)")
print(f"{'scene':9}{'IoU':>6}{'used':>7}  {'naive '+CONT:>14}{'naive prompt':>13}   "
      f"{'fair '+CONT:>13}{'fair prompt':>12}{'fair win':>9}")
agg_c, agg_p, naive_c, naive_p, ious = [], [], [], [], []
for s in SCENES:
    split = json.loads((WORK / f"runs/{s}__{CONT}/split.json").read_text())
    test = split["test"]
    cdir = WORK / f"runs/{s}__{CONT}/renders/test"
    pdir = WORK / f"runs/{s}__prompt/renders/test"
    pc, pp, iou, used = [], [], [], 0
    for name in test:
        st = Path(name).stem
        cr, pr = cdir / f"{st}.png", pdir / f"{st}.png"
        if not cr.exists() or not pr.exists():
            continue
        C = rgb(cr); size = (C.shape[1], C.shape[0])
        P = rgb(pr, size); GT = rgb(DATA / s / "images" / name, size)
        cm = fg(rgb(WORK / f"{s}__{CONT}/images" / name, size))
        pm = fg(rgb(WORK / f"{s}__prompt/images" / name, size))
        inter, union = cm & pm, cm | pm
        iou.append(float(inter.sum()) / max(float(union.sum()), 1.0))
        if inter.mean() < MIN_FG_FRAC:
            continue
        a, b = mpsnr(C, GT, inter), mpsnr(P, GT, inter)
        if a is None or b is None:
            continue
        pc.append(a); pp.append(b); used += 1
    mc, mp = float(np.mean(pc)), float(np.mean(pp))
    miou = float(np.mean(iou)) if iou else float("nan")
    nc, npr = naive(s, CONT), naive(s, "prompt")
    win = CONT if mc > mp else ("prompt" if mp > mc else "tie")
    agg_c.append(mc); agg_p.append(mp); naive_c.append(nc); naive_p.append(npr); ious.append(miou)
    print(f"{s:9}{miou:6.2f}{used:>4}/{len(test):<3} {nc:>14.2f}{npr:>13.2f}   "
          f"{mc:>13.2f}{mp:>12.2f}{win:>9}")
print("-" * 88)
print(f"{'MEAN':9}{np.nanmean(ious):6.2f}{'':>7} {np.mean(naive_c):>14.2f}{np.mean(naive_p):>13.2f}   "
      f"{np.mean(agg_c):>13.2f}{np.mean(agg_p):>12.2f}"
      f"{(CONT if np.mean(agg_c)>np.mean(agg_p) else 'prompt'):>9}")
wins = sum(1 for c, p in zip(agg_c, agg_p) if c > p)
print(f"\n{CONT} wins {wins}/5 scenes on fair metric; "
      f"mean fair PSNR {CONT}={np.mean(agg_c):.2f} vs prompt={np.mean(agg_p):.2f} "
      f"({np.mean(agg_c)-np.mean(agg_p):+.2f} dB)")
