#!/usr/bin/env python3
"""Aggregate per-(scene,variant) metrics.json + mask_stats.json into a comparison.

Outputs:
  <out>/comparison.csv   one row per (scene, variant)
  <out>/comparison.md    per-scene tables, cross-scene means, and an agent-vs-prompt
                          head-to-head (PSNR/SSIM up = better; LPIPS/RMSE down = better)

Run with stdlib only (any python). Reads WORK_ROOT / RESULTS_DIR from the env, or pass
--work / --out.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
from pathlib import Path

METRICS = ["psnr", "ssim", "lpips", "rmse"]
HIGHER_BETTER = {"psnr": True, "ssim": True, "lpips": False, "rmse": False}
EXTRA = ["mean_coverage", "num_gaussians", "train_seconds", "num_test_images", "iters"]


def load_records(work: Path) -> list[dict]:
    recs = []
    runs = work / "runs"
    if not runs.is_dir():
        return recs
    for run_dir in sorted(runs.iterdir()):
        if not run_dir.is_dir() or "__" not in run_dir.name:
            continue
        scene, variant = run_dir.name.split("__", 1)
        m_path = run_dir / "metrics.json"
        if not m_path.exists():
            continue
        m = json.loads(m_path.read_text())
        rec = {"scene": scene, "variant": variant}
        for k in METRICS + ["num_gaussians", "train_seconds", "num_test_images", "iters"]:
            rec[k] = m.get(k)
        stats_path = work / f"{scene}__{variant}" / "mask_stats.json"
        if stats_path.exists():
            rec["mean_coverage"] = json.loads(stats_path.read_text()).get("mean_coverage")
        recs.append(rec)
    return recs


def fmt(v, nd=4):
    if v is None:
        return "-"
    if isinstance(v, float):
        if v != v or v in (float("inf"), float("-inf")):
            return str(v)
        return f"{v:.{nd}f}" if abs(v) < 1000 else f"{v:.1f}"
    return str(v)


def write_csv(recs: list[dict], path: Path) -> None:
    cols = ["scene", "variant"] + METRICS + EXTRA
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in recs:
            w.writerow({c: r.get(c) for c in cols})


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = "| " + " | ".join(headers) + " |\n"
    out += "| " + " | ".join("---" for _ in headers) + " |\n"
    for row in rows:
        out += "| " + " | ".join(row) + " |\n"
    return out


def build_md(recs: list[dict]) -> str:
    scenes = sorted({r["scene"] for r in recs})
    variants = sorted({r["variant"] for r in recs},
                      key=lambda v: {"agent": 0, "prompt": 1, "baseline": 2}.get(v, 3))
    by = {(r["scene"], r["variant"]): r for r in recs}

    md = ["# sam3_agent vs sam3_prompt — COLMAP + 3DGS comparison", ""]
    md.append("Each repo's masked images go through identical shared COLMAP poses + gsplat "
              "training. Metrics are on held-out test views. **PSNR/SSIM higher = better; "
              "LPIPS/RMSE lower = better.** `coverage` = mean fraction of kept (non-black) "
              "pixels — read PSNR alongside it, since more black trivially raises PSNR.")
    md.append("")

    # per-scene tables
    for s in scenes:
        md.append(f"## {s}")
        headers = ["variant", "PSNR↑", "SSIM↑", "LPIPS↓", "RMSE↓", "coverage", "gaussians", "train_s"]
        rows = []
        for v in variants:
            r = by.get((s, v))
            if not r:
                continue
            rows.append([v, fmt(r.get("psnr"), 3), fmt(r.get("ssim"), 4), fmt(r.get("lpips"), 4),
                         fmt(r.get("rmse"), 4), fmt(r.get("mean_coverage"), 3),
                         fmt(r.get("num_gaussians")), fmt(r.get("train_seconds"), 1)])
        md.append(md_table(headers, rows))
        md.append("")

    # cross-scene means
    md.append("## Mean across scenes")
    headers = ["variant"] + [f"{m}{'↑' if HIGHER_BETTER[m] else '↓'}" for m in METRICS] + \
              ["coverage", "train_s"]
    rows = []
    means = {}
    for v in variants:
        vals = {m: [by[(s, v)][m] for s in scenes
                    if (s, v) in by and by[(s, v)].get(m) is not None] for m in METRICS}
        cov = [by[(s, v)]["mean_coverage"] for s in scenes
               if (s, v) in by and by[(s, v)].get("mean_coverage") is not None]
        ts = [by[(s, v)]["train_seconds"] for s in scenes
              if (s, v) in by and by[(s, v)].get("train_seconds") is not None]
        means[v] = {m: (statistics.mean(vals[m]) if vals[m] else None) for m in METRICS}
        rows.append([v] + [fmt(means[v][m], 4) for m in METRICS] +
                    [fmt(statistics.mean(cov), 3) if cov else "-",
                     fmt(statistics.mean(ts), 1) if ts else "-"])
    md.append(md_table(headers, rows))
    md.append("")

    # head-to-head agent vs prompt
    if "agent" in variants and "prompt" in variants:
        md.append("## Head-to-head: agent vs prompt")
        wins = {"agent": 0, "prompt": 0, "tie": 0}
        rows = []
        for s in scenes:
            ra, rp = by.get((s, "agent")), by.get((s, "prompt"))
            if not ra or not rp:
                continue
            cells = [s]
            for m in METRICS:
                a, p = ra.get(m), rp.get(m)
                if a is None or p is None:
                    cells.append("-"); continue
                better_agent = (a > p) if HIGHER_BETTER[m] else (a < p)
                tie = abs(a - p) < 1e-9
                who = "tie" if tie else ("agent" if better_agent else "prompt")
                wins[who] += 1
                cells.append(f"{who} ({fmt(a,3)} vs {fmt(p,3)})")
            rows.append(cells)
        md.append(md_table(["scene"] + [f"{m}" for m in METRICS], rows))
        md.append("")
        md.append(f"**Metric wins** (across scenes × {len(METRICS)} metrics): "
                  f"agent={wins['agent']}, prompt={wins['prompt']}, tie={wins['tie']}")
        md.append("")
        # overall winner by mean
        if means.get("agent") and means.get("prompt"):
            tally = {"agent": 0, "prompt": 0}
            for m in METRICS:
                a, p = means["agent"][m], means["prompt"][m]
                if a is None or p is None:
                    continue
                tally["agent" if ((a > p) if HIGHER_BETTER[m] else (a < p)) else "prompt"] += 1
            overall = "agent" if tally["agent"] > tally["prompt"] else \
                      ("prompt" if tally["prompt"] > tally["agent"] else "tie")
            md.append(f"**Overall (by mean metrics): `{overall}`** "
                      f"(agent leads {tally['agent']}/{len(METRICS)} metrics).")
    return "\n".join(md) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=os.environ.get("WORK_ROOT"))
    ap.add_argument("--out", default=os.environ.get("RESULTS_DIR")
                    or os.path.join(os.environ.get("CMP_ROOT", "."), "results"))
    args = ap.parse_args()
    if not args.work:
        raise SystemExit("error: --work or WORK_ROOT required")
    work = Path(args.work)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    recs = load_records(work)
    if not recs:
        print(f"[agg] no metrics.json found under {work}/runs"); return 1
    write_csv(recs, out / "comparison.csv")
    (out / "comparison.md").write_text(build_md(recs))
    print(f"[agg] wrote {out/'comparison.csv'} and {out/'comparison.md'} ({len(recs)} runs)")
    print((out / "comparison.md").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
