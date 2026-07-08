# sam3_agent vs sam3_prompt — COLMAP + 3DGS comparison

Each repo's masked images go through identical shared COLMAP poses + gsplat training. Metrics are on held-out test views. **PSNR/SSIM higher = better; LPIPS/RMSE lower = better.** `coverage` = mean fraction of kept (non-black) pixels — read PSNR alongside it, since more black trivially raises PSNR.

## bicycle
| variant | PSNR↑ | SSIM↑ | LPIPS↓ | RMSE↓ | coverage | gaussians | train_s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| agent | 22.208 | 0.9218 | 0.0753 | 0.0724 | 0.082 | 1000000 | 768.6 |
| prompt | 25.637 | 0.9544 | 0.0531 | 0.0508 | 0.067 | 1000000 | 789.9 |
| baseline | 21.640 | 0.5722 | 0.4394 | 0.0801 | 0.984 | 1000000 | 912.6 |


## bonsai
| variant | PSNR↑ | SSIM↑ | LPIPS↓ | RMSE↓ | coverage | gaussians | train_s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| agent | 24.094 | 0.9573 | 0.0470 | 0.0524 | 0.051 | 1000000 | 348.7 |
| prompt | 25.511 | 0.9644 | 0.0371 | 0.0424 | 0.053 | 1000000 | 348.8 |
| baseline | 28.237 | 0.9031 | 0.1548 | 0.0375 | 0.909 | 1000000 | 349.7 |


## garden
| variant | PSNR↑ | SSIM↑ | LPIPS↓ | RMSE↓ | coverage | gaussians | train_s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| agent | 24.967 | 0.9486 | 0.0636 | 0.0513 | 0.162 | 1000000 | 862.6 |
| prompt | 26.728 | 0.9535 | 0.0601 | 0.0422 | 0.171 | 1000000 | 855.6 |
| baseline | 23.791 | 0.7139 | 0.2571 | 0.0636 | 0.997 | 1000000 | 1000.0 |


## kitchen
| variant | PSNR↑ | SSIM↑ | LPIPS↓ | RMSE↓ | coverage | gaussians | train_s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| agent | 32.246 | 0.9798 | 0.0219 | 0.0240 | 0.121 | 1000000 | 360.3 |
| prompt | 31.414 | 0.9769 | 0.0245 | 0.0265 | 0.130 | 1000000 | 358.1 |
| baseline | 27.232 | 0.8563 | 0.1425 | 0.0428 | 0.987 | 1000000 | 370.3 |


## stump
| variant | PSNR↑ | SSIM↑ | LPIPS↓ | RMSE↓ | coverage | gaussians | train_s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| agent | 32.374 | 0.9719 | 0.0403 | 0.0217 | 0.062 | 763817 | 781.6 |
| prompt | 29.656 | 0.9581 | 0.0597 | 0.0280 | 0.072 | 763817 | 786.2 |
| baseline | 23.281 | 0.6002 | 0.4523 | 0.0677 | 0.985 | 763817 | 899.0 |


## Mean across scenes
| variant | psnr↑ | ssim↑ | lpips↓ | rmse↓ | coverage | train_s |
| --- | --- | --- | --- | --- | --- | --- |
| agent | 27.1780 | 0.9559 | 0.0496 | 0.0443 | 0.096 | 624.4 |
| prompt | 27.7890 | 0.9615 | 0.0469 | 0.0380 | 0.099 | 627.7 |
| baseline | 24.8364 | 0.7291 | 0.2892 | 0.0584 | 0.972 | 706.3 |


## Head-to-head: agent vs prompt
| scene | psnr | ssim | lpips | rmse |
| --- | --- | --- | --- | --- |
| bicycle | prompt (22.208 vs 25.637) | prompt (0.922 vs 0.954) | prompt (0.075 vs 0.053) | prompt (0.072 vs 0.051) |
| bonsai | prompt (24.094 vs 25.511) | prompt (0.957 vs 0.964) | prompt (0.047 vs 0.037) | prompt (0.052 vs 0.042) |
| garden | prompt (24.967 vs 26.728) | prompt (0.949 vs 0.954) | prompt (0.064 vs 0.060) | prompt (0.051 vs 0.042) |
| kitchen | agent (32.246 vs 31.414) | agent (0.980 vs 0.977) | agent (0.022 vs 0.024) | agent (0.024 vs 0.026) |
| stump | agent (32.374 vs 29.656) | agent (0.972 vs 0.958) | agent (0.040 vs 0.060) | agent (0.022 vs 0.028) |


**Metric wins** (across scenes × 4 metrics): agent=8, prompt=12, tie=0

**Overall (by mean metrics): `prompt`** (agent leads 0/4 metrics).
