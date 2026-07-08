# PSNR / SSIM / LPIPS — agent (d=8) vs prompt (garden & stump)

2 Mip-NeRF360 scenes (garden, stump). Identical shared-COLMAP + gsplat (downsample 8, 7000
iters, MCMC, test-every 8); only the masking repo varies. Standard 3DGS metrics: each render
scored against that repo's own masked ground truth. `agent (d=8)` = fixed sam3_agent
(`--include-top-k 1 --full-res --dilate 8`).

PSNR ↑ better · SSIM ↑ better · LPIPS ↓ better. **Bold = winner.**

| scene | PSNR d=8 | PSNR prompt | Δ PSNR | SSIM d=8 | SSIM prompt | LPIPS d=8 | LPIPS prompt |
|---|---|---|---|---|---|---|---|
| garden  | **28.31** | 26.73 | +1.58 | **0.957** | 0.954 | **0.056** | 0.060 |
| stump   | **31.55** | 29.66 | +1.90 | **0.969** | 0.958 | **0.041** | 0.060 |
| **MEAN** | **29.93** | 28.20 | **+1.73** | **0.963** | 0.956 | **0.049** | 0.060 |

## Reading

- **PSNR** — agent sweeps both scenes: garden +1.58 dB, stump +1.90 dB (mean +1.73).
- **SSIM** — agent wins both (mean 0.963 vs 0.956).
- **LPIPS** (lower better) — agent wins both; biggest gap on stump (0.041 vs 0.060).

**Net:** on these two high mask-overlap scenes the agent (d=8) wins every metric on every scene.
