"""Mask post-processing utilities: union, area filter, dilate, overlay."""

from __future__ import annotations

import numpy as np

try:
    import cv2
except ImportError as e:
    raise ImportError(
        "opencv-python is required for mask utilities: pip install opencv-python"
    ) from e


def union_masks(masks, scores, score_thr: float) -> np.ndarray:
    """Combine instance masks into one uint8 mask (255 where any kept mask is True).

    masks: array-like [N, H, W] bool/0-1.
    scores: array-like [N] float, parallel to `masks`.
    Raises ValueError if no mask's score >= score_thr.
    """
    masks = np.asarray(masks)
    scores = np.asarray(scores)
    if masks.ndim != 3:
        raise ValueError(f"masks must be [N,H,W], got shape {masks.shape}")
    if len(scores) != len(masks):
        raise ValueError(f"scores ({len(scores)}) and masks ({len(masks)}) length mismatch")
    keep = scores >= score_thr
    if not keep.any():
        smax = float(scores.max()) if len(scores) else float("nan")
        raise ValueError(f"no mask above score {score_thr} (max score {smax:.3f})")
    union = np.any(masks[keep].astype(bool), axis=0)
    return union.astype(np.uint8) * 255


def filter_min_area(mask: np.ndarray, min_area: int) -> np.ndarray:
    """Zero out connected components smaller than `min_area` pixels."""
    if min_area <= 0:
        return mask
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = mask.copy()
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            out[labels == i] = 0
    return out


def dilate(mask: np.ndarray, px: int) -> np.ndarray:
    """Dilate `mask` by an elliptical kernel of size px x px."""
    if px <= 0:
        return mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (px, px))
    return cv2.dilate(mask, k, iterations=1)


def overlay(image: np.ndarray, mask: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Blend a red tint onto `image` (HxWx3 RGB uint8) where `mask` == 255."""
    out = image.copy()
    red = np.zeros_like(out)
    red[..., 0] = 255
    m = mask > 0
    out[m] = (alpha * red[m] + (1.0 - alpha) * out[m]).astype(np.uint8)
    return out
