# Final comparison — dilated agent (`agent4`) vs `prompt` (5 Mip-NeRF360 scenes)

Identical shared-COLMAP + gsplat (downsample 8, 7000 iters, MCMC, test-every 8). `agent4` = fixed agent + `--dilate 16` (output-res superset mask).

## Naive PSNR (original benchmark metric — render vs own masked GT)

| scene | agent4 | prompt | winner |
|---|---|---|---|
| bicycle | **23.68** | 25.64 | prompt |
| garden | **27.91** | 26.73 | agent4 |
| stump | **31.33** | 29.66 | agent4 |
| bonsai | **23.22** | 25.51 | prompt |
| kitchen | **30.37** | 31.41 | prompt |
| **mean** | **27.30** | 27.79 | prompt |

## Fair PSNR (confound-free — render vs TRUE GT on shared foreground)

| scene | views | mask IoU | agent4 | prompt | winner |
|---|---|---|---|---|---|
| bicycle | 17 | 0.83 | **14.17** | 16.31 | prompt |
| garden | 24 | 0.96 | **25.39** | 22.06 | agent4 |
| stump | 14 | 0.82 | **22.20** | 22.73 | prompt |
| bonsai | 31 | 0.77 | **14.19** | 15.85 | prompt |
| kitchen | 35 | 0.94 | **24.80** | 20.69 | agent4 |
| **mean** | | | **20.15** | 19.53 | agent4 |

## SSIM / LPIPS / object-miss

| scene | SSIM agent4 | SSIM prompt | LPIPS agent4 | LPIPS prompt | miss agent4 | miss prompt |
|---|---|---|---|---|---|---|
| bicycle | 0.955 | 0.954 | 0.051 | 0.053 | 1.5% | 1.5% |
| garden | 0.955 | 0.954 | 0.059 | 0.060 | 0.0% | 0.0% |
| stump | 0.967 | 0.958 | 0.044 | 0.060 | 21.6% | 15.2% |
| bonsai | 0.954 | 0.964 | 0.049 | 0.037 | 23.6% | 26.7% |
| kitchen | 0.975 | 0.977 | 0.027 | 0.024 | 0.0% | 0.0% |
| **mean** | 0.961 | 0.961 | 0.046 | 0.047 | 9.4% | 8.7% |
