"""Orchestrate SAM 3 segment -> mask cleanup -> LaMa inpaint -> save."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from . import mask_utils


@dataclass
class RemovalConfig:
    score_thr: float = 0.5
    mask_threshold: float = 0.5
    min_area: int = 64
    dilate_px: int = 15
    max_side: int = 2048
    save_mask: bool = True
    save_overlay: bool = False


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
    out_img = inpainter.inpaint(image, mask_pil, max_side=cfg.max_side)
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
        "n_masks_raw": int(len(seg.masks)),
        "n_masks_kept": int((seg.scores >= cfg.score_thr).sum()) if len(seg.scores) else 0,
        "scores": [float(s) for s in seg.scores.tolist()],
        "config": asdict(cfg),
    }
    with open(str(out_path) + ".meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    return meta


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
