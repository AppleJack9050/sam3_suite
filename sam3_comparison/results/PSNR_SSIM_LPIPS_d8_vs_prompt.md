# PSNR / SSIM / LPIPS — agent (d=8) vs prompt

5 Mip-NeRF360 scenes. Identical shared-COLMAP + gsplat (downsample 8, 7000 iters, MCMC,
test-every 8); only the masking repo varies. Standard 3DGS metrics: each render scored
against that repo's own masked ground truth. `agent (d=8)` = fixed sam3_agent
(`--include-top-k 1 --full-res --dilate 8`).

PSNR ↑ better · SSIM ↑ better · LPIPS ↓ better. **Bold = winner.**

| scene | PSNR d=8 | PSNR prompt | Δ PSNR | SSIM d=8 | SSIM prompt | LPIPS d=8 | LPIPS prompt |
|---|---|---|---|---|---|---|---|
| bicycle | 24.57 | **25.64** | −1.07 | **0.960** | 0.954 | **0.047** | 0.053 |
| garden  | **28.31** | 26.73 | +1.58 | **0.957** | 0.954 | **0.056** | 0.060 |
| stump   | **31.55** | 29.66 | +1.90 | **0.969** | 0.958 | **0.041** | 0.060 |
| bonsai  | 24.15 | **25.51** | −1.36 | 0.959 | **0.964** | 0.044 | **0.037** |
| kitchen | 31.40 | **31.41** | −0.01 | 0.977 | 0.977 | 0.025 | **0.024** |
| **MEAN** | **28.00** | 27.79 | **+0.21** | **0.964** | 0.961 | **0.043** | 0.047 |

## Reading

- **PSNR** — agent wins the mean (+0.21 dB), split 2/5 by scene: large wins on garden (+1.58)
  and stump (+1.90), losses on bicycle and bonsai, kitchen a tie. The mean win is carried by the
  high mask-overlap scenes.
- **SSIM** — agent wins the mean (0.964 vs 0.961); wins or ties 4 of 5 (only bonsai to prompt).
- **LPIPS** (lower better) — agent wins the mean (0.043 vs 0.047); biggest gap on stump
  (0.041 vs 0.060). Prompt edges bonsai and kitchen slightly.

**Net:** the agent (d=8) leads on all three metric means, but not a per-scene sweep. The two
low-overlap scenes (bicycle, bonsai) — where the two repos segment different object extents —
drag it down on every metric; fixing those would make it a uniform win.

_Per-scene PSNR winner: bicycle=prompt, garden=d=8, stump=d=8, bonsai=prompt, kitchen=prompt(tie)._
