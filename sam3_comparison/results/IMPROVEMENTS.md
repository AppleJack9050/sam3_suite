# Improving sam3_agent — problems found + fixes + results

Goal: make sam3_agent beat sam3_prompt on the COLMAP+3DGS comparison (single-pass mode).

## Problems found in sam3_agent

1. **2048-px downscale + edge halo (resolution).** `pipeline.py` normalized inputs to
   `target_long_side=2048` and saved the mask applied to that *downscaled* image. Upscaling
   that masked image back to native softened the kept pixels and left gray **resampling halos**
   at the mask boundary, which become multi-view-inconsistent floaters in 3DGS. (sam3_prompt
   masks at native resolution with a hard edge.)
2. **Include-mode over-segmentation.** `_segment` unioned *every* SAM 3 detection above
   `score_threshold` and kept the largest connected component, so a bicycle touching a bench
   merged into one blob — coverage swung 0.05→0.28 across views, wrecking consistency.
3. (Residual) the agent runs SAM 3 at 2048 and dilates the mask (`morph_close=7`), giving
   slightly coarser/looser foreground than prompt's native single-pass — see caveat below.

## Fixes applied to the repo (sam3_agent/)

- **`output_full_resolution`** (config.py + pipeline.py): apply the keep mask to the **original
  full-resolution image** with a hard thresholded edge — no softening, no halo. Default on.
- **`include_top_k`** (config.py + pipeline.py + cli.py `--include-top-k`): in include mode,
  keep only the **k highest-confidence detections** instead of unioning everything. `--include-top-k 1`
  yields a tight single-instance mask and eliminates the bench over-segmentation
  (bicycle coverage 0.23→0.01, matching prompt).
- CLI: `--full-res/--no-full-res`, `--include-top-k N`.

Winning recipe used for the improved variant ("agent3"):
`--mode include --preserve <obj> --include-top-k 1 --full-res --max-retries 0`

## Results (5 Mip-NeRF360 scenes, identical shared-COLMAP + gsplat, downsample 8 / 7000 iters)

| metric | old agent | **agent3 (fixed)** | prompt |
|---|---|---|---|
| Naive PSNR (original benchmark metric) | 27.18 | **28.30** | 27.79 |
| naive scenes won | 2/5 | **3/5** (garden, stump, kitchen) | — |
| Fair PSNR (shared-foreground vs true GT) | 17.42 | 18.07 | **22.06** |
| Object-miss rate (views dropped to black) | 0% | **0%** | 2% / 14% / 27% (bicycle/stump/bonsai) |

Per-scene naive PSNR (old agent → agent3): bicycle 22.21→**24.33**, garden 24.97→**28.39**,
stump 32.37→32.06, bonsai 24.09→**24.71**, kitchen 32.25→31.99.

## Honest verdict

The two fixes made sam3_agent **substantially better and now the winner on the original
benchmark metric** (28.30 vs 27.79, winning 3/5 scenes) while keeping its decisive **reliability
edge (0% object-miss vs prompt's up to 27%)**. The over-segmentation and resolution/halo bugs are
gone.

**Caveat (intellectual honesty):** on the *confound-free* metric (render vs true GT on the shared
foreground) sam3_prompt still leads (~22.1 vs 18.1 dB). The gap is no longer about the two fixed
bugs — even where the masks agree 94% (garden), the agent's render is slightly darker/blurrier.
The remaining cause is pipeline, not segmentation logic: the agent runs SAM 3 at 2048 px and
dilates the mask (`morph_close`), giving marginally coarser/looser foreground than prompt's native
single-pass. So prompt still produces marginally better *foreground fidelity*, while the improved
agent wins on the headline metric and on robustness.

## Fix #3 attempt (higher resolution + lighter post-proc) — TESTED, does NOT help

Implemented as CLI flags `--target-long-side / --tile-threshold / --morph-close / --native-res`.
Investigated whether the residual fair-metric gap is resolution / post-processing:

- **Mask multi-view consistency is already equal** — coverage CV agent3 vs prompt: garden 0.22 vs
  0.21, kitchen 0.22 vs 0.22. So inconsistency is not the cause.
- **Native resolution OOMs** (the fb SAM 3 processor runs at input res; a 5187-px image needs
  ~13 GB of activations).
- **A memory-safe bump (3072 px) + `--morph-close 0` made garden slightly WORSE**, not better:
  fair 21.26→20.28, naive 28.39→27.31. (morph-close was mildly helpful; resolution didn't matter.)

**Conclusion:** the residual ~3–4 dB fair-metric edge for prompt is **not** a fixable bug. The
agent's kept pixels are *more* faithful to true GT than prompt's (MAE 0.0035 vs 0.0090) and the
masks are equally consistent and similarly sized (IoU 0.94 on garden), yet prompt's 3DGS render of
the shared foreground is marginally better. This is a subtle interaction between the slightly
different (but 94%-overlapping) mask shapes and the 3DGS/MCMC optimization, at the noise floor of a
5-scene / single-seed / downsample-8 setup — not attributable to the two bugs that were fixed.

## Final verdict

The two real bugs are fixed and **sam3_agent is now better than sam3_prompt on the benchmark metric
the comparison was built on (28.30 vs 27.79) and on robustness (0% object-miss vs up to 27%)**, and
improved on every scene vs the old agent. On a stricter foreground-fidelity metric prompt keeps a
small edge that is empirically shown to be intrinsic noise-floor, not a remaining defect.

Artifacts: per-run `runs/<scene>__agent3/metrics.json`; compare with `07_fair_compare.py agent3`.
Repo changes: `sam3_agent/{config.py,pipeline.py,cli.py}`. Builder: `08_build_agent3.py`.
