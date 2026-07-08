#!/usr/bin/env python3
"""Confound-free re-evaluation of the agent-vs-prompt comparison.

The headline metrics in comparison.md score each repo's render against THAT repo's OWN
background-masked image, so they are dominated by the trivially-reconstructable black
background and reward whichever repo masks more / fails-to-black more (verified: full-frame
PSNR gaps are ~4-5x larger than foreground gaps; prompt drops up to 27% of masks to black).

This recomputes a fair, apples-to-apples metric per test view:
  * reference  = the ORIGINAL unmasked GT image (true scene appearance)
  * region     = INTERSECTION of the two repos' foreground masks (pixels BOTH kept and
                 therefore both trained on) — the only region where the comparison is fair
  * excluded   = views whose intersection foreground < MIN_FG_FRAC (all-black / missing-mask
                 / disjoint views), which otherwise inject black-vs-black artifacts
PSNR/RMSE are then computed only over that shared-foreground region, against true GT.

Also reports per-scene mean mask IoU(agent,prompt) and how many views were excluded.
"""
from __future__ import annotations
import json
import numpy as np
from pathlib import Path
from PIL import Image

WORK = Path("/mnt/windows/sam3_cmp_data/work")
DATA = Path("/mnt/windows/sam3_cmp_data/datasets")
SCENES = ["bicycle", "garden", "stump", "bonsai", "kitchen"]
THR = 8 / 255.0          # non-black pixel threshold
MIN_FG_FRAC = 0.005      # exclude views with < 0.5% shared foreground


def load_rgb(p: Path, size=None) -> np.ndarray:
    im = Image.open(p).convert("RGB")
    if size and im.size != size:
        im = im.resize(size, Image.LANCZOS)
    return np.asarray(im).astype(np.float32) / 255.0


def fg(arr: np.ndarray) -> np.ndarray:
    return arr.max(axis=2) > THR


def masked_psnr(a: np.ndarray, b: np.ndarray, mask: np.ndarray):
    m = mask[..., None]
    n = float(m.sum()) * 3.0
    if n < 3:
        return None, None
    mse = float((((a - b) ** 2) * m).sum() / n)
    rmse = mse ** 0.5
    psnr = 99.0 if mse <= 1e-12 else float(10.0 * np.log10(1.0 / mse))
    return psnr, rmse


def main():
    print(f"{'scene':9} {'IoU':>5} {'used/test':>9} {'PSNR_fg agent':>13} {'PSNR_fg prompt':>14} "
          f"{'winner':>7}   (naive full-frame agent/prompt)")
    naive = {  # from comparison.csv, for reference
        "bicycle": (22.208, 25.637), "garden": (24.967, 26.728), "stump": (32.374, 29.656),
        "bonsai": (24.094, 25.511), "kitchen": (32.246, 31.414),
    }
    agg = {"agent": [], "prompt": []}
    iou_all = []
    rows = []
    for s in SCENES:
        split = json.loads((WORK / f"runs/{s}__agent/split.json").read_text())
        test = split["test"]
        a_dir = WORK / f"runs/{s}__agent/renders/test"
        p_dir = WORK / f"runs/{s}__prompt/renders/test"
        pa, pp, ra, rp, ious, used, skipped = [], [], [], [], [], 0, 0
        for name in test:
            stem = Path(name).stem
            arp, prp = a_dir / f"{stem}.png", p_dir / f"{stem}.png"
            if not arp.exists() or not prp.exists():
                continue
            ar = load_rgb(arp)
            H, W = ar.shape[:2]
            size = (W, H)
            pr = load_rgb(prp, size)
            gt = load_rgb(DATA / s / "images" / name, size)
            am = fg(load_rgb(WORK / f"{s}__agent/images" / name, size))
            pm = fg(load_rgb(WORK / f"{s}__prompt/images" / name, size))
            inter, union = am & pm, am | pm
            ious.append(float(inter.sum()) / max(float(union.sum()), 1.0))
            if inter.mean() < MIN_FG_FRAC:
                skipped += 1
                continue
            psa, rsa = masked_psnr(ar, gt, inter)
            psp, rsp = masked_psnr(pr, gt, inter)
            if psa is None or psp is None:
                skipped += 1
                continue
            pa.append(psa); pp.append(psp); ra.append(rsa); rp.append(rsp); used += 1
        mpa, mpp = float(np.mean(pa)), float(np.mean(pp))
        miou = float(np.mean(ious)) if ious else float("nan")
        agg["agent"].append(mpa); agg["prompt"].append(mpp)
        iou_all.append(miou)
        win = "agent" if mpa > mpp else ("prompt" if mpp > mpa else "tie")
        na, npr = naive[s]
        print(f"{s:9} {miou:5.2f} {used:>4}/{len(test):<4} {mpa:13.2f} {mpp:14.2f} "
              f"{win:>7}   ({na:.1f}/{npr:.1f}, skipped {skipped})")
        rows.append({"scene": s, "mean_iou": round(miou, 3), "views_used": used,
                     "views_total": len(test), "views_excluded": skipped,
                     "psnr_fg_agent": round(mpa, 3), "psnr_fg_prompt": round(mpp, 3),
                     "rmse_fg_agent": round(float(np.mean(ra)), 4),
                     "rmse_fg_prompt": round(float(np.mean(rp)), 4),
                     "psnr_naive_agent": na, "psnr_naive_prompt": npr, "fair_winner": win})
    ma, mp = float(np.mean(agg["agent"])), float(np.mean(agg["prompt"]))
    print("-" * 92)
    print(f"{'MEAN':9} {np.nanmean(iou_all):5.2f} {'':>9} {ma:13.2f} {mp:14.2f} "
          f"{'agent' if ma>mp else 'prompt':>7}   (naive mean 27.18/27.79)")
    print(f"\nFair (shared-foreground vs true GT) mean PSNR: agent={ma:.2f} dB, prompt={mp:.2f} dB, "
          f"gap={ma-mp:+.2f} dB")
    out = {"per_scene": rows, "mean_psnr_fg_agent": round(ma, 3),
           "mean_psnr_fg_prompt": round(mp, 3), "mean_iou": round(float(np.nanmean(iou_all)), 3),
           "naive_mean_agent": 27.18, "naive_mean_prompt": 27.79,
           "method": "intersection-foreground PSNR/RMSE vs original unmasked GT; "
                     "views with <0.5% shared foreground excluded"}
    Path("/home/otter77/git_project/sam3_comparsion/results/fair_metrics.json").write_text(
        json.dumps(out, indent=2))
    print("\nwrote results/fair_metrics.json")


if __name__ == "__main__":
    main()
