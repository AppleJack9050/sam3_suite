import numpy as np
import pytest

from sam3_prompt import mask_utils


def test_union_masks_basic():
    # Three instance masks at disjoint corners; only masks 0 and 1 pass score_thr.
    masks = np.zeros((3, 10, 10), dtype=bool)
    masks[0, :5, :5] = True       # top-left
    masks[1, 5:, 5:] = True       # bottom-right
    masks[2, 8:, :3] = True       # bottom-left, dropped by score
    scores = np.array([0.9, 0.7, 0.2])
    out = mask_utils.union_masks(masks, scores, score_thr=0.5)
    assert out.dtype == np.uint8
    assert out.shape == (10, 10)
    assert out[0, 0] == 255       # mask 0 kept
    assert out[9, 9] == 255       # mask 1 kept
    assert out[9, 0] == 0         # mask 2 dropped (only mask that covered this pixel)


def test_union_masks_all_dropped_raises():
    masks = np.zeros((1, 4, 4), dtype=bool)
    masks[0, 0, 0] = True
    scores = np.array([0.1])
    with pytest.raises(ValueError):
        mask_utils.union_masks(masks, scores, score_thr=0.5)


def test_union_masks_length_mismatch_raises():
    masks = np.zeros((2, 4, 4), dtype=bool)
    scores = np.array([0.9])
    with pytest.raises(ValueError):
        mask_utils.union_masks(masks, scores, score_thr=0.5)


def test_filter_min_area_drops_small():
    m = np.zeros((20, 20), dtype=np.uint8)
    m[0:2, 0:2] = 255    # area 4 — drop
    m[5:15, 5:15] = 255  # area 100 — keep
    out = mask_utils.filter_min_area(m, min_area=10)
    assert out[0, 0] == 0
    assert out[10, 10] == 255


def test_filter_min_area_zero_is_noop():
    m = np.zeros((5, 5), dtype=np.uint8)
    m[0, 0] = 255
    out = mask_utils.filter_min_area(m, min_area=0)
    assert np.array_equal(m, out)


def test_dilate_grows_mask():
    m = np.zeros((20, 20), dtype=np.uint8)
    m[10, 10] = 255
    out = mask_utils.dilate(m, px=5)
    assert int((out > 0).sum()) > 1


def test_dilate_zero_is_noop():
    m = np.zeros((5, 5), dtype=np.uint8)
    m[2, 2] = 255
    out = mask_utils.dilate(m, px=0)
    assert np.array_equal(m, out)


def test_overlay_red_tints_masked_pixels():
    img = np.zeros((4, 4, 3), dtype=np.uint8)
    mask = np.zeros((4, 4), dtype=np.uint8)
    mask[1:3, 1:3] = 255
    out = mask_utils.overlay(img, mask, alpha=1.0)
    assert (out[1:3, 1:3, 0] == 255).all()
    assert (out[1:3, 1:3, 1] == 0).all()
    assert (out[0, 0] == 0).all()
