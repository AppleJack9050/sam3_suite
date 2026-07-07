#!/usr/bin/env python3
"""Build masked dataset variants for one scene, one per repo.

For a scene with COLMAP poses, run each repo's SAM3 masker over the images and
assemble a gsplat_eval-ready variant directory:

    <work>/<scene>__<repo>/
        images/        masked images, named EXACTLY like the COLMAP image names
        sparse/0/      symlink to the shared COLMAP model (or a carved copy if --img-cap)
        mask_stats.json  per-variant coverage summary

Repos:
  prompt    -> sam3_prompt  `sam3-extract --prompt "<obj>" --bg black`   (env: sam3)
  agent     -> sam3_agent   `python -m sam3_agent --mode include --preserve "<obj>"` (env: sam3-agent)
  baseline  -> raw, unmasked images (context only)

The training loader opens images_dir/<COLMAP name> and the evaluator matches GT by
stem, so every variant gets exactly one file per COLMAP image under its exact name.
Resolution/format differences between repos are irrelevant downstream (gsplat resizes
to the downsampled camera size for both train and eval); we still normalize each
output to the source image's native size for cleanliness. Coverage is computed
uniformly as the mean fraction of non-black pixels in the final images.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SIDE_CAR_MARKERS = ("_mask", ".mask", ".overlay")


def list_colmap_images(src_images: Path) -> list[str]:
    names = [p.name for p in sorted(src_images.iterdir())
             if p.is_file() and p.suffix.lower() in IMG_EXTS]
    if not names:
        sys.exit(f"error: no images found in {src_images}")
    return names


def save_normalized(masked: Image.Image, target_size: tuple[int, int], dest: Path) -> float:
    """Resize `masked` to target_size, save to dest (format by extension), return coverage."""
    img = masked.convert("RGB")
    if img.size != target_size:
        img = img.resize(target_size, Image.LANCZOS)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ext = dest.suffix.lower()
    if ext in (".jpg", ".jpeg"):
        img.save(dest, format="JPEG", quality=95)
    else:
        img.save(dest)
    arr = np.asarray(img)
    nonblack = (arr.max(axis=2) > 8)
    return float(nonblack.mean())


def black_like(size: tuple[int, int], dest: Path) -> float:
    Image.new("RGB", size, (0, 0, 0)).save(dest)
    return 0.0


def run_prompt(prompt_bin: str, staging: Path, out_dir: Path, prompt: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [prompt_bin,
           "--input-dir", str(staging), "--output-dir", str(out_dir),
           "--prompt", prompt, "--bg", "black", "--max-side", "0",
           "--recursive", "-v"]
    print("[mask] prompt:", " ".join(cmd), file=sys.stderr)
    # sam3-extract exits 1 if ANY image errored (e.g. "no masks for this prompt").
    # Those are per-image outcomes -> filled black during normalization. Tolerate
    # non-zero here; build_variant guards against a total (all-missing) failure.
    r = subprocess.run(cmd)
    if r.returncode != 0:
        print(f"[mask] prompt exited {r.returncode} (per-image errors tolerated)", file=sys.stderr)


def run_agent(agent_py: str, agent_repo: str, names: list[str], src_images: Path,
              out_dir: Path, prompt: str, use_llm: bool, max_retries: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_dir.parent / f"{out_dir.name}_manifest.jsonl"
    with manifest.open("w") as f:
        for n in names:
            stem = Path(n).stem
            f.write(json.dumps({"input": str(src_images / n),
                                "output": str(out_dir / stem)}) + "\n")
    cmd = [agent_py, "-m", "sam3_agent", "--batch", str(manifest),
           "--mode", "include", "--preserve", prompt,
           "--format", "png", "--device", "cuda",
           "--max-retries", str(max_retries),
           # fixed-agent recipe: tight single instance + native-res hard-edge output
           # + a small output-res dilation (superset of FG) for downstream 3DGS fidelity.
           # dilate=8 is the sweet spot: wins naive PSNR + SSIM + LPIPS vs prompt while
           # nearly matching its fair PSNR (d=16 over-dilates, losing naive for no fair gain).
           "--include-top-k", "1", "--full-res", "--dilate", "8"]
    if use_llm:
        cmd.append("--use-llm")
    print("[mask] agent:", " ".join(cmd), "(cwd=%s)" % agent_repo, file=sys.stderr)
    r = subprocess.run(cmd, cwd=agent_repo)
    if r.returncode != 0:
        print(f"[mask] agent exited {r.returncode} (per-image errors tolerated)", file=sys.stderr)


def find_prompt_output(out_dir: Path, stem: str) -> Path | None:
    for p in out_dir.rglob(f"{stem}.*"):
        if any(m in p.name for m in SIDE_CAR_MARKERS) or p.suffix == ".json":
            continue
        if p.suffix.lower() in IMG_EXTS:
            return p
    return None


def build_variant(repo: str, scene: str, prompt: str, names: list[str],
                  src_images: Path, variant_dir: Path, args) -> dict:
    images_out = variant_dir / "images"
    if not args.force and images_out.is_dir() and \
            sum(1 for _ in images_out.iterdir()) >= len(names):
        print(f"[mask] {scene}/{repo}: already built ({len(names)} imgs), skipping", file=sys.stderr)
        stats_path = variant_dir / "mask_stats.json"
        return json.loads(stats_path.read_text()) if stats_path.exists() else {}

    # clean rebuild of images/
    if images_out.exists():
        for p in images_out.iterdir():
            p.unlink()
    images_out.mkdir(parents=True, exist_ok=True)

    # produce raw masker outputs (except baseline which uses the source directly)
    work_repo = variant_dir / "_raw"
    produced_lookup = None  # callable stem -> Path|None
    if repo == "baseline":
        produced_lookup = lambda st: src_images / next(n for n in names if Path(n).stem == st)
    elif repo == "prompt":
        run_prompt(args.prompt_bin, args.staging, work_repo, prompt)
        produced_lookup = lambda st: find_prompt_output(work_repo, st)
    elif repo == "agent":
        run_agent(args.agent_py, args.agent_repo, names, src_images, work_repo, prompt,
                  args.use_llm, args.max_retries)
        produced_lookup = lambda st: (work_repo / f"{st}.png") if (work_repo / f"{st}.png").exists() else None
    else:
        sys.exit(f"error: unknown repo {repo}")

    # normalize -> images_out/<exact colmap name>, compute coverage
    covs, missing = [], 0
    for n in names:
        stem = Path(n).stem
        size = Image.open(src_images / n).size  # native (W, H)
        src_out = produced_lookup(stem)
        dest = images_out / n
        if src_out is not None and Path(src_out).exists():
            covs.append(save_normalized(Image.open(src_out), size, dest))
        else:
            missing += 1
            covs.append(black_like(size, dest))
    if missing:
        print(f"[mask] {scene}/{repo}: {missing}/{len(names)} images had no mask -> black", file=sys.stderr)
    if missing == len(names):
        raise RuntimeError(f"{scene}/{repo}: masker produced NO usable outputs "
                           f"(all {missing} missing) — likely a model/load failure, aborting")

    setup_sparse(variant_dir, names, args)

    stats = {"scene": scene, "repo": repo, "prompt": prompt, "n_images": len(names),
             "n_missing": missing, "mean_coverage": float(np.mean(covs)),
             "use_llm": bool(args.use_llm) if repo == "agent" else None}
    (variant_dir / "mask_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"[mask] {scene}/{repo}: built {len(names)} imgs, mean_coverage={stats['mean_coverage']:.3f}",
          file=sys.stderr)
    return stats


def _clear_sparse(sparse_link: Path) -> None:
    """Remove an existing sparse/ entry whether it's a symlink or a real dir."""
    if sparse_link.is_symlink():
        sparse_link.unlink()
    elif sparse_link.exists():
        shutil.rmtree(sparse_link)


def setup_sparse(variant_dir: Path, names: list[str], args) -> None:
    sparse_link = variant_dir / "sparse"
    src_sparse = Path(args.src) / "sparse"
    if args.img_cap and args.img_cap > 0:
        # carve a reduced model so load_scene only references the capped image set
        out0 = sparse_link / "0"
        if (out0 / "cameras.bin").exists() and not args.force:
            return
        _clear_sparse(sparse_link)            # drop any stale symlink/real dir
        out0.mkdir(parents=True, exist_ok=True)
        listfile = variant_dir / "_image_list.txt"
        listfile.write_text("\n".join(names) + "\n")
        cmd = [args.envpy_base, args.split_colmap,
               "--model_path", str(src_sparse / "0"),
               "--image_list", str(listfile),
               "--output_path", str(out0)]
        print("[mask] carve:", " ".join(cmd), file=sys.stderr)
        subprocess.run(cmd, check=True)
    else:
        # symlink the shared full model (replace any stale carved dir / symlink)
        _clear_sparse(sparse_link)
        sparse_link.symlink_to(src_sparse, target_is_directory=True)


def stage_images(scene_staging: Path, names: list[str], src_images: Path) -> None:
    scene_staging.mkdir(parents=True, exist_ok=True)
    existing = {p.name for p in scene_staging.iterdir()} if scene_staging.exists() else set()
    if existing == set(names):
        return
    for p in scene_staging.iterdir():
        p.unlink()
    for n in names:
        (scene_staging / n).symlink_to(src_images / n)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--src", required=True, help="dataset dir for this scene (has images/, sparse/0/)")
    ap.add_argument("--work", required=True, help="WORK_ROOT")
    ap.add_argument("--repos", required=True, help="space separated: e.g. 'agent prompt baseline'")
    ap.add_argument("--img-cap", type=int, default=0)
    ap.add_argument("--use-llm", action="store_true")
    ap.add_argument("--max-retries", type=int, default=0,
                    help="sam3_agent quality-retry budget; 0 = single pass (fast, no LLM calls)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--prompt-bin", required=True)
    ap.add_argument("--agent-py", required=True)
    ap.add_argument("--agent-repo", required=True)
    ap.add_argument("--envpy-base", required=True, help="python used to run split_colmap")
    ap.add_argument("--split-colmap", required=True)
    args = ap.parse_args()

    src_images = Path(args.src) / "images"
    args.staging = Path(args.work) / "_staging" / args.scene

    names = list_colmap_images(src_images)
    if args.img_cap and args.img_cap > 0:
        names = names[: args.img_cap]
    print(f"[mask] {args.scene}: {len(names)} images, prompt='{args.prompt}'", file=sys.stderr)

    repos = args.repos.split()
    if any(r in ("prompt",) for r in repos):
        stage_images(args.staging, names, src_images)

    for repo in repos:
        variant_dir = Path(args.work) / f"{args.scene}__{repo}"
        build_variant(repo, args.scene, args.prompt, names, src_images, variant_dir, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
