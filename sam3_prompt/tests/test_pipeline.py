from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from sam3_prompt import pipeline


@dataclass
class _FakeSeg:
    masks: np.ndarray
    scores: np.ndarray
    boxes: np.ndarray


class _FakeSegmenter:
    """Returns a single instance mask passed in at construction."""

    def __init__(self, mask_2d: np.ndarray, score: float = 0.9):
        self._mask = mask_2d
        self._score = score

    def segment(self, image, prompt, score_thr=0.5, mask_threshold=0.5):
        return _FakeSeg(
            masks=self._mask[None].astype(bool),
            scores=np.array([self._score], dtype=float),
            boxes=np.array([[0.0, 0.0, float(image.width), float(image.height)]]),
        )


class _FakeInpainter:
    """Sets masked pixels to mid-gray so tests can verify 'something changed'."""

    def inpaint(self, image, mask, max_side=2048):
        arr = np.array(image).copy()
        m = np.array(mask) > 0
        arr[m] = 128
        return Image.fromarray(arr)


def _write_solid_image(path: Path, size=(32, 32), color=200) -> None:
    img = np.full((size[1], size[0], 3), color, dtype=np.uint8)
    Image.fromarray(img).save(path)


def test_run_removal_writes_all_sidecars(tmp_path: Path):
    img_path = tmp_path / "in.png"
    out_path = tmp_path / "out.png"
    _write_solid_image(img_path)

    mask2d = np.zeros((32, 32), dtype=bool)
    mask2d[8:24, 8:24] = True

    seg = _FakeSegmenter(mask2d, score=0.9)
    inp = _FakeInpainter()
    cfg = pipeline.RemovalConfig(
        min_area=4, dilate_px=0, max_side=0, save_mask=True, save_overlay=True,
    )
    meta = pipeline.run_removal(img_path, "thing", out_path, seg, inp, cfg)

    assert out_path.exists()
    assert (tmp_path / "out.png.mask.png").exists()
    assert (tmp_path / "out.png.overlay.png").exists()
    assert (tmp_path / "out.png.meta.json").exists()
    assert meta["n_masks_kept"] == 1
    assert meta["prompt"] == "thing"

    arr = np.array(Image.open(out_path))
    assert arr[16, 16].tolist() == [128, 128, 128]
    assert arr[0, 0].tolist() == [200, 200, 200]


def test_run_removal_no_save_mask(tmp_path: Path):
    img_path = tmp_path / "in.png"
    out_path = tmp_path / "out.png"
    _write_solid_image(img_path)
    mask2d = np.zeros((32, 32), dtype=bool)
    mask2d[8:24, 8:24] = True

    seg = _FakeSegmenter(mask2d, score=0.9)
    inp = _FakeInpainter()
    cfg = pipeline.RemovalConfig(
        min_area=4, dilate_px=0, max_side=0, save_mask=False, save_overlay=False,
    )
    pipeline.run_removal(img_path, "thing", out_path, seg, inp, cfg)
    assert out_path.exists()
    assert not (tmp_path / "out.png.mask.png").exists()
    assert not (tmp_path / "out.png.overlay.png").exists()


def test_run_removal_score_below_thr_raises(tmp_path: Path):
    img_path = tmp_path / "in.png"
    _write_solid_image(img_path)
    mask2d = np.ones((32, 32), dtype=bool)
    seg = _FakeSegmenter(mask2d, score=0.1)  # below thr
    inp = _FakeInpainter()
    with pytest.raises(RuntimeError):
        pipeline.run_removal(img_path, "x", tmp_path / "out.png", seg, inp)


def test_run_removal_empty_after_min_area_raises(tmp_path: Path):
    img_path = tmp_path / "in.png"
    _write_solid_image(img_path)
    mask2d = np.zeros((32, 32), dtype=bool)
    mask2d[0, 0] = True  # 1-pixel speck
    seg = _FakeSegmenter(mask2d, score=0.9)
    inp = _FakeInpainter()
    cfg = pipeline.RemovalConfig(min_area=64, dilate_px=0, max_side=0)
    with pytest.raises(RuntimeError):
        pipeline.run_removal(img_path, "x", tmp_path / "out.png", seg, inp, cfg)


def test_run_segment_only_writes_mask(tmp_path: Path):
    img_path = tmp_path / "in.png"
    out_mask = tmp_path / "mask.png"
    _write_solid_image(img_path)
    mask2d = np.zeros((32, 32), dtype=bool)
    mask2d[4:12, 4:12] = True

    seg = _FakeSegmenter(mask2d, score=0.9)
    cfg = pipeline.RemovalConfig(min_area=4, dilate_px=0)
    info = pipeline.run_segment_only(img_path, "thing", out_mask, seg, cfg)
    assert out_mask.exists()
    assert info["n_masks_kept"] == 1
    m = np.array(Image.open(out_mask).convert("L"))
    assert m[5, 5] == 255
    assert m[20, 20] == 0
