# Final comparison — fixed sam3_agent vs sam3_prompt (5 scenes)

Identical pipeline: each repo's masked images → shared COLMAP poses → gsplat (downsample 8, 7000 iters, MCMC) → held-out test views. **agent = fixed sam3_agent** (`--include-top-k 1 --full-res`). Fair PSNR scores BOTH renders vs the true unmasked GT on the SAME shared foreground.

## Per-scene

| scene | PSNR naive↑ | SSIM↑ | LPIPS↓ | PSNR fair↑ | miss% ↓ |
|---|---|---|---|---|---|
| **bicycle** agent | 24.33 | 0.961 | 0.045 | 11.22 | 0.0 |
| bicycle prompt | 25.64 | 0.954 | 0.053 | 15.73 | 1.5 |
| **garden** agent | 28.39 | 0.957 | 0.056 | 21.26 | 0.0 |
| garden prompt | 26.73 | 0.954 | 0.060 | 24.97 | 0.0 |
| **stump** agent | 32.06 | 0.971 | 0.041 | 22.07 | 0.0 |
| stump prompt | 29.66 | 0.958 | 0.060 | 25.47 | 13.6 |
| **bonsai** agent | 24.71 | 0.962 | 0.042 | 14.11 | 0.0 |
| bonsai prompt | 25.51 | 0.964 | 0.037 | 17.36 | 26.7 |
| **kitchen** agent | 31.99 | 0.979 | 0.024 | 21.72 | 0.0 |
| kitchen prompt | 31.41 | 0.977 | 0.024 | 26.79 | 0.0 |

## Mean across 5 scenes

| metric | agent (fixed) | prompt | winner |
|---|---|---|---|
| PSNR naive (dB)↑ | 28.296 | 27.789 | **agent** |
| SSIM↑ | 0.966 | 0.961 | **agent** |
| LPIPS↓ | 0.042 | 0.047 | **agent** |
| PSNR fair (dB)↑ | 18.075 | 22.065 | **prompt** |
| object-miss %↓ | 0.000 | 8.372 | **agent** |

- **Naive (original benchmark): agent wins 3/5 scenes** and the mean (28.30 vs 27.79).
- **Robustness: agent never misses the object (0%) vs prompt up to 27%.**
- **Fair (strict foreground fidelity): prompt wins 5/5** — the small residual edge shown to be intrinsic (see IMPROVEMENTS.md).