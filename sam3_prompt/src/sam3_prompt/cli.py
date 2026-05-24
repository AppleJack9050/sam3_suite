"""Command-line entry points: sam3-remove and sam3-segment."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

from .pipeline import (
    RemovalConfig,
    parse_fill_color,
    run_extract,
    run_extract_batch,
    run_removal,
    run_removal_batch,
    run_segment_only,
)


def _shared_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--image", type=Path, default=None,
                   help="Single input image path (use this OR --input-dir)")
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
    if args.image is not None and not args.image.exists():
        sys.exit(f"error: --image not found: {args.image}")
    if not args.prompt.strip():
        sys.exit("error: --prompt is empty")


def _make_cfg(
    args: argparse.Namespace,
    *,
    save_mask: bool = False,
    save_overlay: bool = False,
    save_meta: bool = False,
    fill_spec: Optional[str] = None,
) -> RemovalConfig:
    try:
        fill_color = parse_fill_color(fill_spec)
    except ValueError as e:
        sys.exit(f"error: {e}")
    return RemovalConfig(
        score_thr=args.score_thr,
        mask_threshold=args.mask_threshold,
        min_area=args.min_area,
        dilate_px=args.dilate_px,
        max_side=args.max_side,
        save_mask=save_mask,
        save_overlay=save_overlay,
        save_meta=save_meta,
        fill_color=fill_color,
    )


def remove_main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="sam3-remove",
        description="Remove a text-prompted region from an image using SAM 3. "
                    "By default the region is filled with black; pass --inpaint to "
                    "use LaMa instead.",
    )
    _shared_args(p)
    p.add_argument("--out", type=Path, default=None,
                   help="Output image path (use with --image)")
    p.add_argument("--input-dir", type=Path, default=None,
                   help="Input folder of images for batch mode (use with --output-dir)")
    p.add_argument("--output-dir", type=Path, default=None,
                   help="Output folder for batch mode")
    p.add_argument("--recursive", action="store_true", default=False,
                   help="In batch mode, recurse into subdirectories (mirrors structure under --output-dir)")
    p.add_argument("--save-mask", action="store_true", default=False,
                   help="Also write <out>.mask.png (binary mask)")
    p.add_argument("--save-overlay", action="store_true", default=False,
                   help="Also write <out>.overlay.png (red-tinted mask preview)")
    p.add_argument("--save-meta", action="store_true", default=False,
                   help="Also write <out>.meta.json (run metadata)")
    p.add_argument(
        "--fill", type=str, default="black",
        help="Color used to fill the masked region. Default: black. "
             "Values: black, white, transparent, #RRGGBB, or R,G,B. "
             "Ignored when --inpaint is set.",
    )
    p.add_argument(
        "--inpaint", action="store_true", default=False,
        help="Use LaMa to inpaint the masked region instead of a solid fill. "
             "Overrides --fill. Downloads ~200 MB of LaMa weights on first run.",
    )
    args = p.parse_args(argv)
    _check_input(args)

    # Validate mode: exactly one of (--image+--out) or (--input-dir+--output-dir).
    single = args.image is not None or args.out is not None
    batch = args.input_dir is not None or args.output_dir is not None
    if single and batch:
        sys.exit("error: use either --image/--out (single) OR --input-dir/--output-dir (batch), not both")
    if not single and not batch:
        sys.exit("error: provide --image/--out (single) or --input-dir/--output-dir (batch)")
    if single and (args.image is None or args.out is None):
        sys.exit("error: --image and --out are both required for single mode")
    if batch and (args.input_dir is None or args.output_dir is None):
        sys.exit("error: --input-dir and --output-dir are both required for batch mode")
    if batch and not args.input_dir.is_dir():
        sys.exit(f"error: --input-dir is not a directory: {args.input_dir}")

    # --inpaint overrides --fill (fill_spec=None means LaMa mode in pipeline).
    fill_spec = None if args.inpaint else args.fill
    cfg = _make_cfg(
        args,
        save_mask=args.save_mask,
        save_overlay=args.save_overlay,
        save_meta=args.save_meta,
        fill_spec=fill_spec,
    )

    from .segment import Sam3Segmenter

    if args.verbose:
        print(f"[sam3-remove] loading SAM 3 ({args.sam3_model}) on {args.device}...", file=sys.stderr)
    try:
        segmenter = Sam3Segmenter(args.sam3_model, device=args.device)
    except (RuntimeError, ImportError) as e:
        sys.exit(f"error: {e}")

    inpainter = None
    if cfg.fill_color is None:
        from .inpaint import LamaInpainter
        if args.verbose:
            print("[sam3-remove] loading LaMa...", file=sys.stderr)
        try:
            inpainter = LamaInpainter()
        except ImportError as e:
            sys.exit(f"error: {e}")
    elif args.verbose:
        print(f"[sam3-remove] fill mode: {args.fill} (skipping LaMa)", file=sys.stderr)

    if single:
        if cfg.fill_color is not None and cfg.fill_color[3] < 255 and args.out.suffix.lower() not in (".png", ".webp", ".tiff", ".tif"):
            print(
                f"warning: --fill transparent requires an alpha-capable format; "
                f"saving to {args.out.suffix or '<no ext>'} will drop transparency.",
                file=sys.stderr,
            )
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

    # Batch mode.
    def _progress(idx, total, in_path, out_path, status, err):
        if status == "ok":
            print(f"[{idx}/{total}] {in_path}  ->  {out_path}", file=sys.stderr)
        else:
            print(f"[{idx}/{total}] {in_path}  ERROR: {err}  (continuing)", file=sys.stderr)

    try:
        summary = run_removal_batch(
            args.input_dir, args.prompt, args.output_dir,
            segmenter, inpainter, cfg,
            recursive=args.recursive,
            on_progress=_progress if args.verbose else None,
        )
    except (RuntimeError, NotADirectoryError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    print(
        f"[sam3-remove] batch done: {summary['processed']}/{summary['total']} processed, "
        f"{len(summary['errors'])} errors -> {summary['out_dir']}",
        file=sys.stderr,
    )
    return 0 if not summary["errors"] else 1


def segment_main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="sam3-segment",
        description="Save a binary mask for a text-prompted region (skip inpainting).",
    )
    _shared_args(p)
    p.add_argument("--out-mask", required=True, type=Path, help="Output mask path (PNG)")
    args = p.parse_args(argv)
    if args.image is None:
        sys.exit("error: --image is required for sam3-segment")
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


def extract_main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="sam3-extract",
        description="Extract a text-prompted region from an image using SAM 3. "
                    "The masked region is kept; everything else becomes transparent "
                    "(or filled with --bg).",
    )
    _shared_args(p)
    p.add_argument("--out", type=Path, default=None,
                   help="Output image path (use with --image). PNG recommended for transparency.")
    p.add_argument("--input-dir", type=Path, default=None,
                   help="Input folder of images for batch mode (use with --output-dir)")
    p.add_argument("--output-dir", type=Path, default=None,
                   help="Output folder for batch mode")
    p.add_argument("--recursive", action="store_true", default=False,
                   help="In batch mode, recurse into subdirectories")
    p.add_argument("--save-mask", action="store_true", default=False,
                   help="Also write <out>.mask.png (binary mask)")
    p.add_argument("--save-overlay", action="store_true", default=False,
                   help="Also write <out>.overlay.png (red-tinted mask preview)")
    p.add_argument("--save-meta", action="store_true", default=False,
                   help="Also write <out>.meta.json (run metadata)")
    p.add_argument(
        "--bg", type=str, default="transparent",
        help="Color used to fill the UNmasked region. Default: transparent. "
             "Values: transparent, black, white, #RRGGBB, or R,G,B[,A].",
    )
    args = p.parse_args(argv)
    _check_input(args)

    single = args.image is not None or args.out is not None
    batch = args.input_dir is not None or args.output_dir is not None
    if single and batch:
        sys.exit("error: use either --image/--out (single) OR --input-dir/--output-dir (batch), not both")
    if not single and not batch:
        sys.exit("error: provide --image/--out (single) or --input-dir/--output-dir (batch)")
    if single and (args.image is None or args.out is None):
        sys.exit("error: --image and --out are both required for single mode")
    if batch and (args.input_dir is None or args.output_dir is None):
        sys.exit("error: --input-dir and --output-dir are both required for batch mode")
    if batch and not args.input_dir.is_dir():
        sys.exit(f"error: --input-dir is not a directory: {args.input_dir}")

    # In extract mode, --bg=transparent means "no fill", everything else is a real color.
    bg_spec = None if args.bg.strip().lower() == "transparent" else args.bg
    # parse_fill_color treats this string the same way; for the transparent case we
    # pass fill_color=None so apply_extract produces a fully transparent background.
    try:
        bg_color = parse_fill_color(bg_spec) if bg_spec is not None else None
    except ValueError as e:
        sys.exit(f"error: {e}")
    cfg = RemovalConfig(
        score_thr=args.score_thr,
        mask_threshold=args.mask_threshold,
        min_area=args.min_area,
        dilate_px=args.dilate_px,
        max_side=args.max_side,
        save_mask=args.save_mask,
        save_overlay=args.save_overlay,
        save_meta=args.save_meta,
        fill_color=bg_color,
    )

    from .segment import Sam3Segmenter

    if args.verbose:
        print(f"[sam3-extract] loading SAM 3 ({args.sam3_model}) on {args.device}...", file=sys.stderr)
    try:
        segmenter = Sam3Segmenter(args.sam3_model, device=args.device)
    except (RuntimeError, ImportError) as e:
        sys.exit(f"error: {e}")

    want_alpha = cfg.fill_color is None or cfg.fill_color[3] < 255

    if single:
        if want_alpha and args.out.suffix.lower() not in (".png", ".webp", ".tiff", ".tif"):
            print(
                f"warning: transparent background requires an alpha-capable format; "
                f"saving to {args.out.suffix or '<no ext>'} will drop transparency.",
                file=sys.stderr,
            )
        try:
            meta = run_extract(args.image, args.prompt, args.out, segmenter, cfg)
        except RuntimeError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        if args.verbose:
            print(
                f"[sam3-extract] wrote {args.out}  "
                f"(kept {meta['n_masks_kept']}/{meta['n_masks_raw']} masks)",
                file=sys.stderr,
            )
        return 0

    def _progress(idx, total, in_path, out_path, status, err):
        if status == "ok":
            print(f"[{idx}/{total}] {in_path}  ->  {out_path}", file=sys.stderr)
        else:
            print(f"[{idx}/{total}] {in_path}  ERROR: {err}  (continuing)", file=sys.stderr)

    try:
        summary = run_extract_batch(
            args.input_dir, args.prompt, args.output_dir,
            segmenter, cfg,
            recursive=args.recursive,
            on_progress=_progress if args.verbose else None,
        )
    except (RuntimeError, NotADirectoryError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    print(
        f"[sam3-extract] batch done: {summary['processed']}/{summary['total']} processed, "
        f"{len(summary['errors'])} errors -> {summary['out_dir']}",
        file=sys.stderr,
    )
    return 0 if not summary["errors"] else 1


def main(argv=None) -> int:
    return remove_main(argv)
