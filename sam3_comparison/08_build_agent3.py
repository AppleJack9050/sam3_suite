#!/usr/bin/env python3
"""Build the IMPROVED agent variant ('agent3') using the fixed sam3_agent:
  --mode include --preserve <obj> --include-top-k 1 --full-res --max-retries 0
i.e. native-resolution hard-edge output (fix #1) + single best instance, no
over-segmentation (fix #2). The agent now outputs native masked images directly,
so normalization is just rename -> exact COLMAP name + drop the _mask sidecar.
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
SCENES = sys.argv[1:] or list(PROMPTS)
IMG_EXT = {".jpg", ".jpeg", ".png"}


def main():
    for s in SCENES:
        src = DATA / s / "images"
        names = sorted(p.name for p in src.iterdir() if p.suffix.lower() in IMG_EXT)
        out = WORK / f"{s}__agent3"
        raw = out / "_raw"
        raw.mkdir(parents=True, exist_ok=True)
        # manifest: output basename = COLMAP stem (agent appends .png + _mask.png)
        manifest = out / "_manifest.jsonl"
        with manifest.open("w") as f:
            for n in names:
                f.write(json.dumps({"input": str(src / n), "output": str(raw / Path(n).stem)}) + "\n")
        cmd = [AGENT_PY, "-m", "sam3_agent", "--batch", str(manifest),
               "--mode", "include", "--preserve", PROMPTS[s],
               "--include-top-k", "1", "--full-res", "--max-retries", "0",
               "--format", "png", "--device", "cuda"]
        print(f"[agent3] masking {s} (prompt='{PROMPTS[s]}')", flush=True)
        subprocess.run(cmd, cwd=AGENT_REPO, check=False)
        # normalize -> images/<exact COLMAP name>
        img_out = out / "images"
        img_out.mkdir(exist_ok=True)
        for p in img_out.iterdir():
            p.unlink()
        covs, missing = [], 0
        for n in names:
            stem = Path(n).stem
            srcimg = Image.open(src / n).convert("RGB")
            W, H = srcimg.size
            mpath = raw / f"{stem}.png"
            dest = img_out / n
            if mpath.exists():
                im = Image.open(mpath).convert("RGB")
                if im.size != (W, H):
                    im = im.resize((W, H), Image.LANCZOS)
                if dest.suffix.lower() in (".jpg", ".jpeg"):
                    im.save(dest, format="JPEG", quality=95)
                else:
                    im.save(dest)
                covs.append(float((np.asarray(im).max(2) > 8).mean()))
            else:
                missing += 1
                Image.new("RGB", (W, H), (0, 0, 0)).save(dest)
                covs.append(0.0)
        link = out / "sparse"
        if link.is_symlink():
            link.unlink()
        elif link.exists():
            import shutil; shutil.rmtree(link)
        link.symlink_to(DATA / s / "sparse", target_is_directory=True)
        (out / "mask_stats.json").write_text(json.dumps(
            {"scene": s, "repo": "agent3", "prompt": PROMPTS[s], "n_images": len(names),
             "n_missing": missing, "mean_coverage": float(np.mean(covs)),
             "recipe": "include top_k=1, full_res, max_retries=0"}, indent=2))
        print(f"[agent3] {s}: {len(names)} imgs, missing={missing}, mean_coverage={np.mean(covs):.3f}", flush=True)
    print("[agent3] masking done")


if __name__ == "__main__":
    main()
