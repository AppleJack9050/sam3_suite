"""SAM 3 wrapper: text-prompted instance segmentation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass
class SegmentResult:
    masks: np.ndarray   # [N, H, W] bool
    scores: np.ndarray  # [N] float
    boxes: np.ndarray   # [N, 4] xyxy float


class Sam3Segmenter:
    """Load SAM 3 once, reuse for many segment() calls."""

    def __init__(self, model_id: str = "facebook/sam3", device: str = "cuda"):
        try:
            import torch
            from transformers import Sam3Model, Sam3Processor
        except ImportError as e:
            raise ImportError(
                "transformers>=4.58 is required for SAM 3. "
                "Run scripts/install.sh or `pip install 'transformers>=4.58,<6'`."
            ) from e

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is not available. Re-run with --device cpu, or install a "
                "CUDA-enabled PyTorch (see scripts/install.sh)."
            )

        self._torch = torch
        device_map = "auto" if device == "cuda" else None
        try:
            self.model = Sam3Model.from_pretrained(model_id, device_map=device_map)
            self.processor = Sam3Processor.from_pretrained(model_id)
        except Exception as e:
            msg = str(e).lower()
            if any(k in msg for k in ("gated", "401", "403", "access", "restricted")):
                raise RuntimeError(
                    f"{model_id} is gated on Hugging Face. Accept the license at "
                    f"https://huggingface.co/{model_id} and run `huggingface-cli login`."
                ) from e
            raise
        if device == "cpu":
            self.model.to("cpu")

    def segment(
        self,
        image: Image.Image,
        prompt: str,
        score_thr: float = 0.5,
        mask_threshold: float = 0.5,
    ) -> SegmentResult:
        torch = self._torch
        inputs = self.processor(images=image, text=prompt, return_tensors="pt").to(
            self.model.device
        )
        with torch.no_grad():
            outputs = self.model(**inputs)
        results = self.processor.post_process_instance_segmentation(
            outputs,
            threshold=score_thr,
            mask_threshold=mask_threshold,
            target_sizes=inputs["original_sizes"].tolist(),
        )[0]

        masks = results["masks"]
        scores = results["scores"]
        boxes = results["boxes"]
        if len(masks) == 0:
            return SegmentResult(
                masks=np.zeros((0, image.height, image.width), dtype=bool),
                scores=np.zeros((0,), dtype=float),
                boxes=np.zeros((0, 4), dtype=float),
            )
        return SegmentResult(
            masks=masks.cpu().numpy().astype(bool),
            scores=scores.cpu().numpy().astype(float),
            boxes=boxes.cpu().numpy().astype(float),
        )
