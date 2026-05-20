"""LaMa inpainting wrapper with optional --max-side scaling."""

from __future__ import annotations

from PIL import Image


class LamaInpainter:
    """Load LaMa once via SimpleLama, reuse for many inpaint() calls."""

    def __init__(self):
        try:
            from simple_lama_inpainting import SimpleLama
        except ImportError as e:
            raise ImportError(
                "simple-lama-inpainting is required. "
                "Install with: pip install --no-deps simple-lama-inpainting"
            ) from e
        # Auto-selects CUDA when available; downloads big-lama.pt (~200 MB) on first run.
        self._lama = SimpleLama()

    def inpaint(
        self,
        image: Image.Image,
        mask: Image.Image,
        max_side: int = 2048,
    ) -> Image.Image:
        if image.mode != "RGB":
            image = image.convert("RGB")
        if mask.mode != "L":
            mask = mask.convert("L")
        if image.size != mask.size:
            raise ValueError(f"image size {image.size} and mask size {mask.size} must match")

        W, H = image.size
        scale = min(1.0, max_side / max(W, H)) if max_side and max_side > 0 else 1.0
        if scale < 1.0:
            nW, nH = int(round(W * scale)), int(round(H * scale))
            img_in = image.resize((nW, nH), Image.LANCZOS)
            mask_in = mask.resize((nW, nH), Image.NEAREST)
        else:
            img_in, mask_in = image, mask

        out = self._lama(img_in, mask_in)
        if out.mode != "RGB":
            out = out.convert("RGB")
        if scale < 1.0:
            out = out.resize((W, H), Image.LANCZOS)
        return out
