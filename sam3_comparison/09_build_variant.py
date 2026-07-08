#!/usr/bin/env python3
"""Build a named improved-agent variant with configurable resolution + post-proc.
Usage: 09_build_variant.py <variant> <target_long_side> <morph_close> <scene...>
e.g.   09_build_variant.py agent4 3072 0 garden
"""
from __future__ import annotations
import json, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image

DATA = Path("/mnt/windows/sam3_cmp_data/datasets")
WORK = Path("/mnt/windows/sam3_cmp_data/work")
AGENT_PY = "/home/otter77/miniconda3/envs/sam3-agent/bin/python"
AGENT_REPO = "/home/otter77/git_project/sam3_agent"
PROMPTS = {"bicycle": "bicycle", "garden": "table", "stump": "tree stump",
           "bonsai": "bonsai", "kitchen": "lego excavator"}

variant, tls, morph = sys.argv[1], sys.argv[2], sys.argv[3]
scenes = sys.argv[4:] or list(PROMPTS)
IMG_EXT = {".jpg", ".jpeg", ".png"}

for s in scenes:
    src = DATA / s / "images"
    names = sorted(p.name for p in src.iterdir() if p.suffix.lower() in IMG_EXT)
    out = WORK / f"{s}__{variant}"; raw = out / "_raw"; raw.mkdir(parents=True, exist_ok=True)
    manifest = out / "_manifest.jsonl"
    with manifest.open("w") as f:
        for n in names:
            f.write(json.dumps({"input": str(src / n), "output": str(raw / Path(n).stem)}) + "\n")
    cmd = [AGENT_PY, "-m", "sam3_agent", "--batch", str(manifest),
           "--mode", "include", "--preserve", PROMPTS[s], "--include-top-k", "1",
           "--full-res", "--max-retries", "0", "--target-long-side", tls,
           "--tile-threshold", tls, "--morph-close", morph,
           "--format", "png", "--device", "cuda"]
    print(f"[{variant}] masking {s} (tls={tls}, morph={morph})", flush=True)
    subprocess.run(cmd, cwd=AGENT_REPO, check=False)
    img_out = out / "images"; img_out.mkdir(exist_ok=True)
    for p in img_out.iterdir(): p.unlink()
    covs, missing = [], 0
    for n in names:
        stem = Path(n).stem; srcimg = Image.open(src / n).convert("RGB"); W, H = srcimg.size
        mpath = raw / f"{stem}.png"; dest = img_out / n
        if mpath.exists():
            im = Image.open(mpath).convert("RGB")
            if im.size != (W, H): im = im.resize((W, H), Image.LANCZOS)
            im.save(dest, format="JPEG", quality=95) if dest.suffix.lower() in (".jpg", ".jpeg") else im.save(dest)
            covs.append(float((np.asarray(im).max(2) > 8).mean()))
        else:
            missing += 1; Image.new("RGB", (W, H), (0, 0, 0)).save(dest); covs.append(0.0)
    link = out / "sparse"
    if link.is_symlink(): link.unlink()
    elif link.exists():
        import shutil; shutil.rmtree(link)
    link.symlink_to(DATA / s / "sparse", target_is_directory=True)
    (out / "mask_stats.json").write_text(json.dumps(
        {"scene": s, "repo": variant, "n_images": len(names), "n_missing": missing,
         "mean_coverage": float(np.mean(covs)), "tls": tls, "morph": morph}, indent=2))
    print(f"[{variant}] {s}: {len(names)} imgs, missing={missing}, cov={np.mean(covs):.3f}", flush=True)
print(f"[{variant}] masking done")
