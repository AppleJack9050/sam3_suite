"""Command-line entry points: sam3-remove and sam3-segment."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .pipeline import RemovalConfig, run_removal, run_segment_only


def _shared_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--image", required=True, type=Path, help="Input image path")
    p.add_argument(
        "--prompt", required=True, type=str,
        help='Concept to segment, as a short noun phrase (e.g. "sky")',
    )
    p.add_argument("--score-thr", type=float, default=0.5,
                   help="Drop instance masks below this confidence (default 0.5)")
    p.add_argument("--mask-threshold", type=float, default=0.5,
                   help="Per-pixel logit threshold in post-processing (default 0.5)")
    p.add_argument("--min-area", type=int, default=64,
                   help="Drop connected components smaller than N px (default 64)")
    p.add_argument("--dilate", type=int, default=15, dest="dilate_px",
                   help="Dilate mask by N px before inpaint; 0 disables (default 15)")
    p.add_argument("--max-side", type=int, default=2048,
                   help="Downscale to this max edge for LaMa, then upscale; 0 disables (default 2048)")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--sam3-model", type=str, default="facebook/sam3")
    p.add_argument("-v", "--verbose", action="store_true")


def _check_input(args: argparse.Namespace) -> None:
    if not args.image.exists():
        sys.exit(f"error: --image not found: {args.image}")
    if not args.prompt.strip():
        sys.exit("error: --prompt is empty")


def _make_cfg(args: argparse.Namespace, *, save_mask: bool = True, save_overlay: bool = False) -> RemovalConfig:
    return RemovalConfig(
        score_thr=args.score_thr,
        mask_threshold=args.mask_threshold,
        min_area=args.min_area,
        dilate_px=args.dilate_px,
        max_side=args.max_side,
        save_mask=save_mask,
        save_overlay=save_overlay,
    )


def remove_main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="sam3-remove",
        description="Remove a text-prompted region from an image using SAM 3 + LaMa.",
    )
    _shared_args(p)
    p.add_argument("--out", required=True, type=Path, help="Output image path")
    p.add_argument("--save-mask", dest="save_mask", action="store_true", default=True,
                   help="Also write <out>.mask.png (default: on)")
    p.add_argument("--no-save-mask", dest="save_mask", action="store_false")
    p.add_argument("--save-overlay", action="store_true", default=False,
                   help="Also write <out>.overlay.png (red-tinted mask preview)")
    args = p.parse_args(argv)
    _check_input(args)

    from .segment import Sam3Segmenter
    from .inpaint import LamaInpainter

    if args.verbose:
        print(f"[sam3-remove] loading SAM 3 ({args.sam3_model}) on {args.device}...", file=sys.stderr)
    try:
        segmenter = Sam3Segmenter(args.sam3_model, device=args.device)
    except (RuntimeError, ImportError) as e:
        sys.exit(f"error: {e}")
    if args.verbose:
        print("[sam3-remove] loading LaMa...", file=sys.stderr)
    try:
        inpainter = LamaInpainter()
    except ImportError as e:
        sys.exit(f"error: {e}")

    cfg = _make_cfg(args, save_mask=args.save_mask, save_overlay=args.save_overlay)
    try:
        meta = run_removal(args.image, args.prompt, args.out, segmenter, inpainter, cfg)
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if args.verbose:
        print(
            f"[sam3-remove] wrote {args.out}  "
            f"(kept {meta['n_masks_kept']}/{meta['n_masks_raw']} masks)",
            file=sys.stderr,
        )
    return 0


def segment_main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="sam3-segment",
        description="Save a binary mask for a text-prompted region (skip inpainting).",
    )
    _shared_args(p)
    p.add_argument("--out-mask", required=True, type=Path, help="Output mask path (PNG)")
    args = p.parse_args(argv)
    _check_input(args)

    from .segment import Sam3Segmenter

    if args.verbose:
        print(f"[sam3-segment] loading SAM 3 ({args.sam3_model}) on {args.device}...", file=sys.stderr)
    try:
        segmenter = Sam3Segmenter(args.sam3_model, device=args.device)
    except (RuntimeError, ImportError) as e:
        sys.exit(f"error: {e}")

    cfg = _make_cfg(args)
    try:
        info = run_segment_only(args.image, args.prompt, args.out_mask, segmenter, cfg)
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if args.verbose:
        print(
            f"[sam3-segment] wrote {args.out_mask}  (kept {info['n_masks_kept']} masks)",
            file=sys.stderr,
        )
    return 0


def main(argv=None) -> int:
    return remove_main(argv)
