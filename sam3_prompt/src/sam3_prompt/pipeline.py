"""Orchestrate SAM 3 segment -> mask cleanup -> LaMa inpaint -> save."""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image

from . import mask_utils

RGBA = Tuple[int, int, int, int]


@dataclass
class RemovalConfig:
    score_thr: float = 0.5
    mask_threshold: float = 0.5
    min_area: int = 64
    dilate_px: int = 15
    max_side: int = 2048
    save_mask: bool = False
    save_overlay: bool = False
    save_meta: bool = False
    # When None, the masked region is inpainted with LaMa.
    # When set (RGBA), inpainting is skipped and the region is filled with this color.
    # Alpha < 255 means "transparent" and forces RGBA output (PNG).
    fill_color: Optional[RGBA] = None


_NAMED_COLORS: dict[str, RGBA] = {
    "black": (0, 0, 0, 255),
    "white": (255, 255, 255, 255),
    "transparent": (0, 0, 0, 0),
}


def parse_fill_color(spec: Optional[str]) -> Optional[RGBA]:
    """Parse a --fill spec into an RGBA tuple.

    Accepts: None, "black"/"white"/"transparent", "#RRGGBB", or "R,G,B"/"R,G,B,A".
    """
    if spec is None:
        return None
    s = spec.strip().lower()
    if s in _NAMED_COLORS:
        return _NAMED_COLORS[s]
    if s.startswith("#") and len(s) == 7:
        try:
            r = int(s[1:3], 16); g = int(s[3:5], 16); b = int(s[5:7], 16)
            return (r, g, b, 255)
        except ValueError:
            pass
    if "," in s:
        try:
            parts = [int(x.strip()) for x in s.split(",")]
            if len(parts) in (3, 4) and all(0 <= v <= 255 for v in parts):
                r, g, b = parts[0], parts[1], parts[2]
                a = parts[3] if len(parts) == 4 else 255
                return (r, g, b, a)
        except ValueError:
            pass
    raise ValueError(
        f"unrecognized --fill color: {spec!r} "
        "(use black|white|transparent|#RRGGBB|R,G,B)"
    )


def apply_fill(image: Image.Image, mask: np.ndarray, rgba: RGBA) -> Image.Image:
    """Replace masked (255) pixels with `rgba`. Returns RGB if opaque, RGBA otherwise."""
    if rgba[3] < 255:
        arr = np.array(image.convert("RGBA"))
        arr[mask > 0] = list(rgba)
        return Image.fromarray(arr, mode="RGBA")
    arr = np.array(image.convert("RGB"))
    arr[mask > 0] = list(rgba[:3])
    return Image.fromarray(arr, mode="RGB")


def apply_extract(
    image: Image.Image,
    mask: np.ndarray,
    bg_color: Optional[RGBA] = None,
) -> Image.Image:
    """Keep only masked (255) pixels; replace the rest with `bg_color`.

    bg_color=None or alpha<255 -> RGBA output (unmasked region transparent or tinted).
    bg_color opaque             -> RGB output with the background filled solid.
    """
    rgb = np.array(image.convert("RGB"))
    m = mask > 0
    if bg_color is None or bg_color[3] < 255:
        h, w = rgb.shape[:2]
        out = np.zeros((h, w, 4), dtype=np.uint8)
        out[m, :3] = rgb[m]
        out[m, 3] = 255
        if bg_color is not None:
            inv = ~m
            out[inv, 0] = bg_color[0]
            out[inv, 1] = bg_color[1]
            out[inv, 2] = bg_color[2]
            out[inv, 3] = bg_color[3]
        return Image.fromarray(out, mode="RGBA")
    out = rgb.copy()
    out[~m] = list(bg_color[:3])
    return Image.fromarray(out, mode="RGB")


def build_mask(seg_result, cfg: RemovalConfig) -> np.ndarray:
    """Combine SAM 3 instance masks into one uint8 [H, W] mask (255 = remove)."""
    if len(seg_result.masks) == 0:
        raise RuntimeError("SAM 3 returned no masks for this prompt")
    try:
        mask = mask_utils.union_masks(seg_result.masks, seg_result.scores, cfg.score_thr)
    except ValueError as e:
        raise RuntimeError(str(e)) from e
    mask = mask_utils.filter_min_area(mask, cfg.min_area)
    if not mask.any():
        raise RuntimeError(
            "no mask region survived score-threshold + min-area filter "
            f"(score_thr={cfg.score_thr}, min_area={cfg.min_area})"
        )
    mask = mask_utils.dilate(mask, cfg.dilate_px)
    return mask


def run_removal(
    image_path,
    prompt: str,
    out_path,
    segmenter,
    inpainter,
    cfg: Optional[RemovalConfig] = None,
) -> dict:
    cfg = cfg or RemovalConfig()
    if cfg.fill_color is None and inpainter is None:
        raise ValueError("inpainter is required when cfg.fill_color is None (LaMa mode)")
    image_path = Path(image_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    image = Image.open(image_path).convert("RGB")
    seg = segmenter.segment(
        image,
        prompt,
        score_thr=cfg.score_thr,
        mask_threshold=cfg.mask_threshold,
    )
    mask = build_mask(seg, cfg)
    mask_pil = Image.fromarray(mask, mode="L")

    if cfg.fill_color is not None:
        out_img = apply_fill(image, mask, cfg.fill_color)
        mode = f"fill({','.join(str(c) for c in cfg.fill_color)})"
    else:
        out_img = inpainter.inpaint(image, mask_pil, max_side=cfg.max_side)
        mode = "lama"
    out_img.save(out_path)

    if cfg.save_mask:
        mask_pil.save(str(out_path) + ".mask.png")
    if cfg.save_overlay:
        ov = mask_utils.overlay(np.array(image), mask)
        Image.fromarray(ov).save(str(out_path) + ".overlay.png")

    meta = {
        "image": str(image_path),
        "prompt": prompt,
        "out": str(out_path),
        "mode": mode,
        "n_masks_raw": int(len(seg.masks)),
        "n_masks_kept": int((seg.scores >= cfg.score_thr).sum()) if len(seg.scores) else 0,
        "scores": [float(s) for s in seg.scores.tolist()],
        "config": asdict(cfg),
    }
    if cfg.save_meta:
        with open(str(out_path) + ".meta.json", "w") as f:
            json.dump(meta, f, indent=2)
    return meta


IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif")


def _iter_images(input_dir: Path, recursive: bool):
    pattern = "**/*" if recursive else "*"
    for p in sorted(input_dir.glob(pattern)):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            yield p


def run_removal_batch(
    input_dir,
    prompt: str,
    output_dir,
    segmenter,
    inpainter,
    cfg: Optional[RemovalConfig] = None,
    recursive: bool = False,
    on_progress=None,
) -> dict:
    """Apply `run_removal` to every image in `input_dir`.

    Mirrors input directory structure under `output_dir` when recursive=True.
    Continues past per-image failures (RuntimeError); raises only for setup errors.
    `on_progress(idx, total, in_path, out_path, status, error)` is called per image,
    where status is "ok" | "error" | "skip".
    """
    cfg = cfg or RemovalConfig()
    if cfg.fill_color is None and inpainter is None:
        raise ValueError("inpainter is required when cfg.fill_color is None (LaMa mode)")
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    if not input_dir.is_dir():
        raise NotADirectoryError(f"--input-dir is not a directory: {input_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = list(_iter_images(input_dir, recursive))
    total = len(paths)
    if total == 0:
        return {"processed": 0, "errors": [], "total": 0, "out_dir": str(output_dir)}

    want_alpha = cfg.fill_color is not None and cfg.fill_color[3] < 255
    processed: list[str] = []
    errors: list[dict] = []

    for idx, in_path in enumerate(paths, start=1):
        rel = in_path.relative_to(input_dir)
        out_name = rel
        if want_alpha and rel.suffix.lower() != ".png":
            out_name = rel.with_suffix(".png")
        out_path = output_dir / out_name

        try:
            run_removal(in_path, prompt, out_path, segmenter, inpainter, cfg)
            processed.append(str(out_path))
            if on_progress is not None:
                on_progress(idx, total, in_path, out_path, "ok", None)
        except RuntimeError as e:
            errors.append({"image": str(in_path), "error": str(e)})
            if on_progress is not None:
                on_progress(idx, total, in_path, out_path, "error", str(e))

    return {
        "total": total,
        "processed": len(processed),
        "errors": errors,
        "out_dir": str(output_dir),
    }


def run_extract(
    image_path,
    prompt: str,
    out_path,
    segmenter,
    cfg: Optional[RemovalConfig] = None,
) -> dict:
    """Write an image containing ONLY the masked region (rest transparent or `cfg.fill_color`)."""
    cfg = cfg or RemovalConfig()
    image_path = Path(image_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    image = Image.open(image_path).convert("RGB")
    seg = segmenter.segment(
        image,
        prompt,
        score_thr=cfg.score_thr,
        mask_threshold=cfg.mask_threshold,
    )
    mask = build_mask(seg, cfg)
    mask_pil = Image.fromarray(mask, mode="L")

    out_img = apply_extract(image, mask, cfg.fill_color)
    out_img.save(out_path)

    if cfg.save_mask:
        mask_pil.save(str(out_path) + ".mask.png")
    if cfg.save_overlay:
        ov = mask_utils.overlay(np.array(image), mask)
        Image.fromarray(ov).save(str(out_path) + ".overlay.png")

    if cfg.fill_color is None:
        mode = "extract(transparent)"
    else:
        mode = f"extract(bg={','.join(str(c) for c in cfg.fill_color)})"
    meta = {
        "image": str(image_path),
        "prompt": prompt,
        "out": str(out_path),
        "mode": mode,
        "n_masks_raw": int(len(seg.masks)),
        "n_masks_kept": int((seg.scores >= cfg.score_thr).sum()) if len(seg.scores) else 0,
        "scores": [float(s) for s in seg.scores.tolist()],
        "config": asdict(cfg),
    }
    if cfg.save_meta:
        with open(str(out_path) + ".meta.json", "w") as f:
            json.dump(meta, f, indent=2)
    return meta


def run_extract_batch(
    input_dir,
    prompt: str,
    output_dir,
    segmenter,
    cfg: Optional[RemovalConfig] = None,
    recursive: bool = False,
    on_progress=None,
) -> dict:
    """Apply `run_extract` to every image in `input_dir`. Mirrors `run_removal_batch`."""
    cfg = cfg or RemovalConfig()
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    if not input_dir.is_dir():
        raise NotADirectoryError(f"--input-dir is not a directory: {input_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = list(_iter_images(input_dir, recursive))
    total = len(paths)
    if total == 0:
        return {"processed": 0, "errors": [], "total": 0, "out_dir": str(output_dir)}

    want_alpha = cfg.fill_color is None or cfg.fill_color[3] < 255
    processed: list[str] = []
    errors: list[dict] = []

    for idx, in_path in enumerate(paths, start=1):
        rel = in_path.relative_to(input_dir)
        out_name = rel
        if want_alpha and rel.suffix.lower() != ".png":
            out_name = rel.with_suffix(".png")
        out_path = output_dir / out_name

        try:
            run_extract(in_path, prompt, out_path, segmenter, cfg)
            processed.append(str(out_path))
            if on_progress is not None:
                on_progress(idx, total, in_path, out_path, "ok", None)
        except RuntimeError as e:
            errors.append({"image": str(in_path), "error": str(e)})
            if on_progress is not None:
                on_progress(idx, total, in_path, out_path, "error", str(e))

    return {
        "total": total,
        "processed": len(processed),
        "errors": errors,
        "out_dir": str(output_dir),
    }


def run_segment_only(
    image_path,
    prompt: str,
    out_mask_path,
    segmenter,
    cfg: Optional[RemovalConfig] = None,
) -> dict:
    cfg = cfg or RemovalConfig()
    image_path = Path(image_path)
    out_mask_path = Path(out_mask_path)
    out_mask_path.parent.mkdir(parents=True, exist_ok=True)

    image = Image.open(image_path).convert("RGB")
    seg = segmenter.segment(
        image,
        prompt,
        score_thr=cfg.score_thr,
        mask_threshold=cfg.mask_threshold,
    )
    mask = build_mask(seg, cfg)
    Image.fromarray(mask, mode="L").save(out_mask_path)
    return {
        "image": str(image_path),
        "prompt": prompt,
        "out_mask": str(out_mask_path),
        "n_masks_kept": int((seg.scores >= cfg.score_thr).sum()) if len(seg.scores) else 0,
    }
