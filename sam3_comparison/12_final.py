#!/usr/bin/env python3
"""Final 5-scene comparison: dilated agent (agent4) vs prompt.

Per scene reports, for each variant:
  - naive PSNR/SSIM/LPIPS  (render vs own masked GT; the original benchmark metric)
  - object-miss rate        (fraction of images masked to ~all-black = object missed)
  - fair PSNR               (render vs TRUE unmasked GT on the shared FG both reconstruct;
                             both renders scored on the SAME pixels -> confound-free)
Writes results/FINAL_COMPARISON_v2.md and prints the table.

Usage: 12_final.py [contender]   (default agent4)
"""
from __future__ import annotations
import json, sys
import numpy as np
from pathlib import Path
from PIL import Image

WORK = Path("/mnt/windows/sam3_cmp_data/work")
DATA = Path("/mnt/windows/sam3_cmp_data/datasets")
OUT = Path("/home/otter77/git_project/sam3_comparsion/results/FINAL_COMPARISON_v2.md")
SCENES = ["bicycle", "garden", "stump", "bonsai", "kitchen"]
THR = 8 / 255.0
CONT = sys.argv[1] if len(sys.argv) > 1 else "agent4"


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


def metrics(scene, v):
    p = WORK / f"runs/{scene}__{v}/metrics.json"
    return json.loads(p.read_text()) if p.exists() else {}


def object_miss(scene, v):
    d = WORK / f"{scene}__{v}/images"
    if not d.is_dir():
        return None
    files = [p for p in d.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    if not files:
        return None
    miss = 0
    for p in files:
        a = np.asarray(Image.open(p).convert("RGB"))
        if (a.max(2) > 8).mean() < 0.005:
            miss += 1
    return miss / len(files)


def src_gt(scene, stem, size):
    for ext in (".JPG", ".jpg", ".png", ".jpeg"):
        c = DATA / scene / "images" / f"{stem}{ext}"
        if c.exists():
            return rgb(c, size)
    return None


def fair_pair(scene):
    """Score CONT and prompt renders vs TRUE GT on the shared (CONT n prompt) FG."""
    try:
        split = json.loads((WORK / f"runs/{scene}__{CONT}/split.json").read_text())
    except FileNotFoundError:
        return None, None, None, 0
    cdir = WORK / f"runs/{scene}__{CONT}/renders/test"
    pdir = WORK / f"runs/{scene}__prompt/renders/test"
    cs, ps, ious, used = [], [], [], 0
    for name in split["test"]:
        st = Path(name).stem
        cr, pr = cdir / f"{st}.png", pdir / f"{st}.png"
        if not cr.exists() or not pr.exists():
            continue
        ci, pi = rgb(cr), rgb(pr)
        gt = src_gt(scene, st, Image.open(pr).size)
        if gt is None:
            continue
        cf, pf = fg(ci), fg(pi)
        inter = cf & pf
        if inter.mean() < 0.005:
            continue
        used += 1
        cs.append(mpsnr(ci, gt, inter)); ps.append(mpsnr(pi, gt, inter))
        union = (cf | pf).sum()
        ious.append(inter.sum() / union if union else 0.0)
    f = lambda x: float(np.mean([v for v in x if v is not None])) if x else None
    return f(cs), f(ps), (float(np.mean(ious)) if ious else None), used


rows = []
for s in SCENES:
    mc, mp = metrics(s, CONT), metrics(s, "prompt")
    fc, fp, iou, used = fair_pair(s)
    rows.append(dict(
        scene=s,
        n_psnr_c=mc.get("psnr"), n_psnr_p=mp.get("psnr"),
        ssim_c=mc.get("ssim"), ssim_p=mp.get("ssim"),
        lpips_c=mc.get("lpips"), lpips_p=mp.get("lpips"),
        miss_c=object_miss(s, CONT), miss_p=object_miss(s, "prompt"),
        fair_c=fc, fair_p=fp, iou=iou, used=used))


def mean(key):
    vals = [r[key] for r in rows if r[key] is not None]
    return float(np.mean(vals)) if vals else None


def cell(v, pct=False, d=2):
    if v is None: return "  —  "
    return f"{v*100:.1f}%" if pct else f"{v:.{d}f}"


lines = []
lines.append(f"# Final comparison — dilated agent (`{CONT}`) vs `prompt` (5 Mip-NeRF360 scenes)\n")
lines.append("Identical shared-COLMAP + gsplat (downsample 8, 7000 iters, MCMC, test-every 8). "
             f"`{CONT}` = fixed agent + `--dilate 16` (output-res superset mask).\n")
lines.append("## Naive PSNR (original benchmark metric — render vs own masked GT)\n")
lines.append(f"| scene | {CONT} | prompt | winner |")
lines.append("|---|---|---|---|")
for r in rows:
    w = CONT if (r['n_psnr_c'] or 0) > (r['n_psnr_p'] or 0) else "prompt"
    lines.append(f"| {r['scene']} | **{cell(r['n_psnr_c'])}** | {cell(r['n_psnr_p'])} | {w} |")
lines.append(f"| **mean** | **{cell(mean('n_psnr_c'))}** | {cell(mean('n_psnr_p'))} | "
             f"{CONT if (mean('n_psnr_c') or 0) > (mean('n_psnr_p') or 0) else 'prompt'} |\n")

lines.append("## Fair PSNR (confound-free — render vs TRUE GT on shared foreground)\n")
lines.append(f"| scene | views | mask IoU | {CONT} | prompt | winner |")
lines.append("|---|---|---|---|---|---|")
for r in rows:
    w = CONT if (r['fair_c'] or 0) > (r['fair_p'] or 0) else "prompt"
    lines.append(f"| {r['scene']} | {r['used']} | {cell(r['iou'])} | **{cell(r['fair_c'])}** | "
                 f"{cell(r['fair_p'])} | {w} |")
lines.append(f"| **mean** | | | **{cell(mean('fair_c'))}** | {cell(mean('fair_p'))} | "
             f"{CONT if (mean('fair_c') or 0) > (mean('fair_p') or 0) else 'prompt'} |\n")

lines.append("## SSIM / LPIPS / object-miss\n")
lines.append(f"| scene | SSIM {CONT} | SSIM prompt | LPIPS {CONT} | LPIPS prompt | miss {CONT} | miss prompt |")
lines.append("|---|---|---|---|---|---|---|")
for r in rows:
    lines.append(f"| {r['scene']} | {cell(r['ssim_c'],d=3)} | {cell(r['ssim_p'],d=3)} | "
                 f"{cell(r['lpips_c'],d=3)} | {cell(r['lpips_p'],d=3)} | "
                 f"{cell(r['miss_c'],pct=True)} | {cell(r['miss_p'],pct=True)} |")
lines.append(f"| **mean** | {cell(mean('ssim_c'),d=3)} | {cell(mean('ssim_p'),d=3)} | "
             f"{cell(mean('lpips_c'),d=3)} | {cell(mean('lpips_p'),d=3)} | "
             f"{cell(mean('miss_c'),pct=True)} | {cell(mean('miss_p'),pct=True)} |\n")

text = "\n".join(lines)
OUT.write_text(text)
print(text)
print(f"\n[written] {OUT}")
