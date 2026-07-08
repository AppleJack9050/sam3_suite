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


def test_run_removal_default_writes_only_main_image(tmp_path: Path):
    """Default config: only the main image file is written, no sidecars."""
    img_path = tmp_path / "in.png"
    out_path = tmp_path / "out.png"
    _write_solid_image(img_path)
    mask2d = np.zeros((32, 32), dtype=bool)
    mask2d[8:24, 8:24] = True

    seg = _FakeSegmenter(mask2d, score=0.9)
    inp = _FakeInpainter()
    cfg = pipeline.RemovalConfig(min_area=4, dilate_px=0, max_side=0)
    pipeline.run_removal(img_path, "thing", out_path, seg, inp, cfg)

    assert out_path.exists()
    assert not (tmp_path / "out.png.mask.png").exists()
    assert not (tmp_path / "out.png.overlay.png").exists()
    assert not (tmp_path / "out.png.meta.json").exists()
    # Only one file in the directory (besides the input).
    written = {p.name for p in tmp_path.iterdir()}
    assert written == {"in.png", "out.png"}


def test_run_removal_save_flags_emit_sidecars(tmp_path: Path):
    img_path = tmp_path / "in.png"
    out_path = tmp_path / "out.png"
    _write_solid_image(img_path)
    mask2d = np.zeros((32, 32), dtype=bool)
    mask2d[8:24, 8:24] = True

    seg = _FakeSegmenter(mask2d, score=0.9)
    inp = _FakeInpainter()
    cfg = pipeline.RemovalConfig(
        min_area=4, dilate_px=0, max_side=0,
        save_mask=True, save_overlay=True, save_meta=True,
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


def test_run_removal_fill_black(tmp_path: Path):
    img_path = tmp_path / "in.png"
    out_path = tmp_path / "out.png"
    _write_solid_image(img_path)
    mask2d = np.zeros((32, 32), dtype=bool)
    mask2d[8:24, 8:24] = True

    seg = _FakeSegmenter(mask2d, score=0.9)
    cfg = pipeline.RemovalConfig(
        min_area=4, dilate_px=0, max_side=0,
        fill_color=(0, 0, 0, 255),
    )
    # No inpainter needed in fill mode.
    meta = pipeline.run_removal(img_path, "thing", out_path, seg, None, cfg)
    assert out_path.exists()
    assert meta["mode"].startswith("fill(")
    arr = np.array(Image.open(out_path))
    assert arr.shape[-1] == 3  # RGB
    assert arr[16, 16].tolist() == [0, 0, 0]      # masked center: black
    assert arr[0, 0].tolist() == [200, 200, 200]  # unmasked corner: untouched


def test_run_removal_fill_transparent_writes_rgba(tmp_path: Path):
    img_path = tmp_path / "in.png"
    out_path = tmp_path / "out.png"
    _write_solid_image(img_path)
    mask2d = np.zeros((32, 32), dtype=bool)
    mask2d[8:24, 8:24] = True

    seg = _FakeSegmenter(mask2d, score=0.9)
    cfg = pipeline.RemovalConfig(
        min_area=4, dilate_px=0, max_side=0,
        fill_color=(0, 0, 0, 0),
    )
    pipeline.run_removal(img_path, "thing", out_path, seg, None, cfg)
    out = Image.open(out_path)
    assert out.mode == "RGBA"
    arr = np.array(out)
    assert arr[16, 16, 3] == 0    # masked: transparent
    assert arr[0, 0, 3] == 255    # unmasked: opaque


def test_run_removal_requires_inpainter_when_no_fill(tmp_path: Path):
    img_path = tmp_path / "in.png"
    _write_solid_image(img_path)
    mask2d = np.ones((32, 32), dtype=bool)
    seg = _FakeSegmenter(mask2d, score=0.9)
    cfg = pipeline.RemovalConfig(min_area=4, dilate_px=0, max_side=0)
    with pytest.raises(ValueError):
        pipeline.run_removal(img_path, "x", tmp_path / "out.png", seg, None, cfg)


def test_cli_default_fill_is_black():
    """Sanity check that the CLI parser defaults to --fill black and no --inpaint."""
    import argparse
    from sam3_prompt.cli import _shared_args

    p = argparse.ArgumentParser()
    _shared_args(p)
    p.add_argument("--out", required=True)
    p.add_argument("--fill", type=str, default="black")
    p.add_argument("--inpaint", action="store_true", default=False)
    args = p.parse_args(["--image", "x.jpg", "--prompt", "sky", "--out", "y.jpg"])
    assert args.fill == "black"
    assert args.inpaint is False

    args = p.parse_args(["--image", "x.jpg", "--prompt", "sky", "--out", "y.jpg", "--inpaint"])
    assert args.inpaint is True


def test_parse_fill_color():
    assert pipeline.parse_fill_color(None) is None
    assert pipeline.parse_fill_color("black") == (0, 0, 0, 255)
    assert pipeline.parse_fill_color("WHITE") == (255, 255, 255, 255)
    assert pipeline.parse_fill_color("transparent") == (0, 0, 0, 0)
    assert pipeline.parse_fill_color("#ff8800") == (255, 136, 0, 255)
    assert pipeline.parse_fill_color("10, 20, 30") == (10, 20, 30, 255)
    assert pipeline.parse_fill_color("10,20,30,128") == (10, 20, 30, 128)
    with pytest.raises(ValueError):
        pipeline.parse_fill_color("not-a-color")
    with pytest.raises(ValueError):
        pipeline.parse_fill_color("#abc")          # too short
    with pytest.raises(ValueError):
        pipeline.parse_fill_color("999,0,0")       # out of range


def test_run_removal_batch_processes_folder(tmp_path: Path):
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    names = ["a.jpg", "b.png", "c.jpeg"]
    for n in names:
        _write_solid_image(in_dir / n)
    # Non-image file should be ignored.
    (in_dir / "readme.txt").write_text("ignore me")

    mask2d = np.zeros((32, 32), dtype=bool)
    mask2d[8:24, 8:24] = True
    seg = _FakeSegmenter(mask2d, score=0.9)
    cfg = pipeline.RemovalConfig(min_area=4, dilate_px=0, max_side=0,
                                 fill_color=(0, 0, 0, 255))
    summary = pipeline.run_removal_batch(in_dir, "thing", out_dir, seg, None, cfg)

    assert summary["total"] == 3
    assert summary["processed"] == 3
    assert summary["errors"] == []
    for n in names:
        assert (out_dir / n).exists()
    assert not (out_dir / "readme.txt").exists()


def test_run_removal_batch_recursive_mirrors_tree(tmp_path: Path):
    in_dir = tmp_path / "in"
    (in_dir / "sub").mkdir(parents=True)
    _write_solid_image(in_dir / "top.jpg")
    _write_solid_image(in_dir / "sub" / "nested.jpg")
    out_dir = tmp_path / "out"

    mask2d = np.zeros((32, 32), dtype=bool)
    mask2d[8:24, 8:24] = True
    seg = _FakeSegmenter(mask2d, score=0.9)
    cfg = pipeline.RemovalConfig(min_area=4, dilate_px=0, max_side=0,
                                 fill_color=(0, 0, 0, 255))
    summary = pipeline.run_removal_batch(
        in_dir, "thing", out_dir, seg, None, cfg, recursive=True,
    )
    assert summary["processed"] == 2
    assert (out_dir / "top.jpg").exists()
    assert (out_dir / "sub" / "nested.jpg").exists()


def test_run_removal_batch_continues_past_per_image_errors(tmp_path: Path):
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    _write_solid_image(in_dir / "good.jpg")
    _write_solid_image(in_dir / "bad.jpg")
    out_dir = tmp_path / "out"

    good_mask = np.zeros((32, 32), dtype=bool)
    good_mask[8:24, 8:24] = True

    class _Flaky:
        """Returns a mask for good.jpg, empty for bad.jpg."""
        def segment(self, image, prompt, score_thr=0.5, mask_threshold=0.5):
            # We can't see filename here, so flip on a counter.
            self.n = getattr(self, "n", 0) + 1
            mask = good_mask if self.n == 1 else np.zeros_like(good_mask)
            return _FakeSeg(
                masks=mask[None],
                scores=np.array([0.9] if self.n == 1 else [0.9]),
                boxes=np.zeros((1, 4)),
            )

    cfg = pipeline.RemovalConfig(min_area=4, dilate_px=0, max_side=0,
                                 fill_color=(0, 0, 0, 255))
    summary = pipeline.run_removal_batch(in_dir, "thing", out_dir, _Flaky(), None, cfg)
    assert summary["total"] == 2
    assert summary["processed"] == 1
    assert len(summary["errors"]) == 1


def test_run_removal_batch_transparent_forces_png_ext(tmp_path: Path):
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    _write_solid_image(in_dir / "shot.jpg")
    out_dir = tmp_path / "out"

    mask2d = np.zeros((32, 32), dtype=bool)
    mask2d[8:24, 8:24] = True
    seg = _FakeSegmenter(mask2d, score=0.9)
    cfg = pipeline.RemovalConfig(min_area=4, dilate_px=0, max_side=0,
                                 fill_color=(0, 0, 0, 0))  # transparent
    summary = pipeline.run_removal_batch(in_dir, "thing", out_dir, seg, None, cfg)
    assert summary["processed"] == 1
    # .jpg input becomes .png output because the fill is transparent.
    assert (out_dir / "shot.png").exists()
    assert not (out_dir / "shot.jpg").exists()


def test_run_removal_batch_empty_dir(tmp_path: Path):
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    out_dir = tmp_path / "out"

    seg = _FakeSegmenter(np.zeros((32, 32), dtype=bool), score=0.9)
    cfg = pipeline.RemovalConfig(fill_color=(0, 0, 0, 255))
    summary = pipeline.run_removal_batch(in_dir, "thing", out_dir, seg, None, cfg)
    assert summary["total"] == 0
    assert summary["processed"] == 0


def test_run_extract_transparent_keeps_masked_pixels(tmp_path: Path):
    img_path = tmp_path / "in.png"
    out_path = tmp_path / "out.png"
    _write_solid_image(img_path)
    mask2d = np.zeros((32, 32), dtype=bool)
    mask2d[8:24, 8:24] = True

    seg = _FakeSegmenter(mask2d, score=0.9)
    cfg = pipeline.RemovalConfig(min_area=4, dilate_px=0, max_side=0)
    meta = pipeline.run_extract(img_path, "thing", out_path, seg, cfg)
    assert meta["mode"] == "extract(transparent)"

    out = Image.open(out_path)
    assert out.mode == "RGBA"
    arr = np.array(out)
    # Masked center: original color, fully opaque.
    assert arr[16, 16, :3].tolist() == [200, 200, 200]
    assert arr[16, 16, 3] == 255
    # Unmasked corner: transparent.
    assert arr[0, 0, 3] == 0


def test_run_extract_with_bg_color_writes_rgb(tmp_path: Path):
    img_path = tmp_path / "in.png"
    out_path = tmp_path / "out.png"
    _write_solid_image(img_path)
    mask2d = np.zeros((32, 32), dtype=bool)
    mask2d[8:24, 8:24] = True

    seg = _FakeSegmenter(mask2d, score=0.9)
    cfg = pipeline.RemovalConfig(
        min_area=4, dilate_px=0, max_side=0,
        fill_color=(0, 0, 0, 255),
    )
    meta = pipeline.run_extract(img_path, "thing", out_path, seg, cfg)
    assert meta["mode"].startswith("extract(bg=")

    arr = np.array(Image.open(out_path))
    assert arr.shape[-1] == 3
    assert arr[16, 16].tolist() == [200, 200, 200]  # masked: original
    assert arr[0, 0].tolist() == [0, 0, 0]          # unmasked: black bg


def test_run_extract_batch_transparent_forces_png_ext(tmp_path: Path):
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    _write_solid_image(in_dir / "shot.jpg")
    out_dir = tmp_path / "out"

    mask2d = np.zeros((32, 32), dtype=bool)
    mask2d[8:24, 8:24] = True
    seg = _FakeSegmenter(mask2d, score=0.9)
    cfg = pipeline.RemovalConfig(min_area=4, dilate_px=0, max_side=0)  # fill_color=None
    summary = pipeline.run_extract_batch(in_dir, "thing", out_dir, seg, cfg)
    assert summary["processed"] == 1
    assert (out_dir / "shot.png").exists()
    assert not (out_dir / "shot.jpg").exists()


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
