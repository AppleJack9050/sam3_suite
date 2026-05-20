# sam3_prompt

Text-prompted region removal for images. Give it an image and a noun phrase like `"sky"` and it returns the same image with that region segmented out and the hole filled — no clicking, no box drawing.

```bash
sam3-remove --image vacation.jpg --prompt "sky" --out vacation_no_sky.jpg
```

Pipeline: [SAM 3](https://huggingface.co/facebook/sam3) (text → instance mask) → mask cleanup (score-filter, min-area, dilate) → [LaMa](https://github.com/advimman/lama) (inpaint the hole).

## Why

SAM 3 segments by *concept* (open-vocabulary noun phrases), not by point/box like SAM 1/2. Pair that with LaMa — which is purpose-built for resolution-robust hole-filling — and you get a one-shot "remove the sky" / "remove the cars" / "remove the person on the left" CLI.

## GPU requirements

Built and tested on **NVIDIA RTX 5090** (Blackwell, `sm_120`, 32 GB). Stable PyTorch wheels lack reliable Blackwell coverage, so the install script uses **PyTorch nightly cu128** — matching the convention from the sibling `gsplat_eval` project.

CPU works (`--device cpu`) but inference is slow (minutes per image).

## Install

```bash
cd /home/otter77/git_project/sam3_prompt
bash scripts/install.sh
conda activate sam3
huggingface-cli login   # one-time: SAM 3 weights are license-gated
```

The install script:
1. creates a `sam3` conda env (Python 3.11),
2. installs PyTorch nightly cu128 and asserts `sm_120`,
3. installs `transformers>=4.58`, `opencv-python`, etc.,
4. installs `simple-lama-inpainting` with `--no-deps` (its own pins block numpy 2 / pillow 10+),
5. `pip install -e .` the project.

You must accept the SAM 3 license at https://huggingface.co/facebook/sam3 in your browser before `from_pretrained` will succeed.

## Use

### Remove a region

```bash
sam3-remove --image vacation.jpg --prompt "sky" --out vacation_no_sky.jpg
```

Outputs:
- `vacation_no_sky.jpg` — the inpainted image,
- `vacation_no_sky.jpg.mask.png` — the binary mask (255 = removed),
- `vacation_no_sky.jpg.meta.json` — run metadata (prompt, scores kept, config).

Add `--save-overlay` to also dump a red-tinted preview of what was masked.

### Just produce a mask (no inpaint)

```bash
sam3-segment --image vacation.jpg --prompt "sky" --out-mask sky.png
```

Useful for tuning `--score-thr`, `--min-area`, `--dilate` without paying the LaMa cost on every run.

### Knobs

| Flag | Default | Purpose |
| --- | --- | --- |
| `--score-thr` | 0.5 | Drop instance masks below this confidence. Raise if SAM 3 grabs extras; lower if it misses small instances. |
| `--mask-threshold` | 0.5 | Per-pixel logit threshold inside `Sam3Processor.post_process_instance_segmentation`. |
| `--min-area` | 64 | Drop connected components smaller than N pixels (kills speckle). |
| `--dilate` | 15 | Grow the mask by N px before inpainting. **Critical**: LaMa leaks edge content from tight masks. Set `0` only if the mask is already loose. |
| `--max-side` | 2048 | Downscale long edge for LaMa, upscale result back. Set `0` to keep native resolution (may OOM at 4K+). |
| `--device` | `cuda` | Force CPU with `--device cpu`. |
| `--sam3-model` | `facebook/sam3` | Pin to a specific SAM 3 checkpoint (e.g. `facebook/sam3.1`). |

## Verify

```bash
bash scripts/smoke_test.sh
```

Runs:
1. CPU pytest (mask utilities + pipeline orchestration with monkeypatched models).
2. CUDA sanity — confirms `sm_120` kernels work.
3. (Manual) end-to-end run — see the Use section.

## How it works

1. **Segment.** `Sam3Model` + `Sam3Processor` from Hugging Face transformers. SAM 3 returns up to N instance masks for the prompt, each with a confidence score.
2. **Combine.** Drop masks below `--score-thr`, OR-union the rest into one binary mask, drop tiny connected components, dilate.
3. **Inpaint.** Pass the original image + mask to `SimpleLama`. LaMa is a Fourier-convolution model trained specifically for large-mask inpainting; it preserves global structure where diffusion inpainters sometimes hallucinate.
4. **Save.** Image + mask + meta sidecar.

## Layout

```
src/sam3_prompt/
├── cli.py          # argparse: sam3-remove, sam3-segment
├── segment.py      # Sam3Segmenter — wraps SAM 3
├── inpaint.py      # LamaInpainter — wraps SimpleLama
├── mask_utils.py   # union, min-area, dilate, overlay
└── pipeline.py     # orchestrator
```

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `OSError: facebook/sam3 is gated` | Accept the license at https://huggingface.co/facebook/sam3, then `huggingface-cli login`. |
| `ImportError: cannot import name 'Sam3Model' from 'transformers'` | `pip install -U "transformers>=4.58,<6"` |
| LaMa output has a visible halo of the removed object | Raise `--dilate` (try 25–35) or lower `--mask-threshold` (try 0.4). |
| CUDA OOM on a huge image | Lower `--max-side` (e.g. `1024`). |
| `prompt 'X' matched nothing` | Lower `--score-thr` (e.g. `0.3`), or rephrase: SAM 3 prefers short noun phrases ("sky", not "the sky in the background"). |
| `no kernel image is available for execution on the device` | You're on a Blackwell GPU with a non-cu128 PyTorch. Re-run `scripts/install.sh`. |

## Sibling projects

- `../gsplat_eval` — 3D Gaussian Splatting evaluation pipeline. Same install pattern (conda env + cu128 nightly).
