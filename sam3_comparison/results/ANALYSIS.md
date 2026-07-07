# sam3_agent vs sam3_prompt — verified analysis

**TL;DR.** Across 5 Mip-NeRF360 object scenes, both repos masked the images (keep the named
object, black out the rest), then went through an identical shared-COLMAP + gsplat pipeline.
The agent was run in **single-pass mode** (no LLM, `--max-retries 0`) for tractability — the
LLM path costs ~1 min/image (~18 h for the sweep) and is *not* exercised here. Under the
raw metric sam3_prompt leads slightly; under a **confound-reduced metric it leads on all 5
scenes**. But the comparison is structurally confounded, so the honest reading is *behavioral*,
not a clean quality score. **sam3_prompt is the better fit for this 3DGS use-case in
single-pass mode, with one real caveat: it fails to find the object far more often.**

---

## 1. Raw result (as produced by the pipeline) — `comparison.md`

Mean over 5 scenes (PSNR/SSIM↑, LPIPS/RMSE↓), GT = each repo's *own* masked images:

| variant | PSNR | SSIM | LPIPS | RMSE | coverage |
|---|---|---|---|---|---|
| agent | 27.18 | 0.956 | 0.050 | 0.044 | 0.096 |
| prompt | **27.79** | **0.962** | **0.047** | **0.038** | 0.099 |
| baseline (raw) | 24.84 | 0.729 | 0.289 | 0.058 | 0.972 |

Per-scene the raw metric splits 3–2: prompt wins bicycle/bonsai/garden; **agent wins
stump (32.4 vs 29.7) and kitchen (32.2 vs 31.4)**.

## 2. Why the raw metric is confounded (adversarial verification, `claim_holds=false`)

Each render is scored against *that repo's own background-masked image*, so PSNR is dominated
by the trivially-reconstructable **black background** and rewards whichever repo masks more /
fails-to-find more. Verified problems:

- **Different regions.** Test-view mask IoU(agent,prompt) is only **0.65 (bicycle), 0.60
  (bonsai), 0.67 (stump)** — the two repos aren't even segmenting the same thing.
- **Miss-rate asymmetry.** sam3_prompt silently drops masks to all-black when SAM3 finds
  nothing — **26.7% of bonsai, 13.6% of stump, 1.5% of bicycle**; sam3_agent drops **0%**
  everywhere. Black-vs-black views score 60–99 dB and inflate prompt's mean.
- The agent's naive "wins" on stump/kitchen are an artifact: it masked *less* (lower
  coverage → more black → higher PSNR vs its own GT), not better reconstruction.

## 3. Confound-reduced metric — `fair_metrics.json` (`05_fair_metrics.py`)

Score both renders against the **original unmasked GT**, only on the **shared (intersection)
foreground** both repos kept, excluding all-black/disjoint views. This removes the
black-background and miss-rate confounds and compares the same pixels against the true scene:

| scene | mask IoU | views used | PSNR_fg agent | PSNR_fg prompt | winner |
|---|---|---|---|---|---|
| bicycle | 0.65 | 25/25 | 11.29 | **15.15** | prompt |
| garden  | 0.94 | 24/24 | 18.36 | **24.93** | prompt |
| stump   | 0.67 | 13/16 | 22.22 | **24.78** | prompt |
| bonsai  | 0.60 | 26/37 | 13.56 | **17.30** | prompt |
| kitchen | 0.93 | 35/35 | 21.69 | **26.76** | prompt |
| **mean** | 0.76 | | **17.42** | **21.78** | **prompt (all 5)** |

When the black-background confound is removed, **sam3_prompt wins every scene** — including the
two the agent "won" naively.

## 4. What actually drives the gap (diagnostic, MAE on shared FG vs true GT)

| scene | training-image agent/prompt | render agent/prompt |
|---|---|---|
| garden | 0.012 / 0.004 | 0.126 / 0.042 |
| stump  | 0.007 / 0.003 | 0.058 / 0.040 |
| kitchen| 0.015 / 0.004 | 0.035 / 0.025 |

Two effects, both properties of the *agent's own pipeline*:
1. **Small image-pipeline confound:** the agent's training images are ~3× farther from true GT
   even on shared pixels (≈0.01 MAE) — its internal **2048-px normalize round-trip** softens
   them. Real but small.
2. **Dominant reconstruction gap:** the agent's *renders* are far worse than its own training
   images would predict (garden 0.126 vs 0.012), while prompt's render stays close to its input
   (0.042 vs 0.004). The agent's resulting 3DGS model is genuinely worse on the shared region —
   consistent with **multi-view-inconsistent / over-segmented masks**.

## 5. Qualitative evidence (montages in `results/montages/`)

GT | agent-mask | prompt-mask | agent-render | prompt-render, for the two split scenes:

- **stump** (agent won raw): agent cuts a clean tight stump; **prompt leaks** to spurious
  similar-bark objects (a floating log, a boulder) that are view-dependent and inject
  inconsistent geometry. Yet on the *shared* stump core, prompt still reconstructs better.
- **bicycle** (prompt won raw): "bicycle" is **ambiguous** (a bike resting on a bench); the
  **agent over-segments the whole bench+bike**, coverage swinging 0.05→0.28 across views,
  wrecking multi-view consistency — its render of `_DSC8800` is nearly all-black/smeary.
  Prompt cleanly isolates the bike.

So the failure modes are distinct: **agent over-segments on ambiguous prompts; prompt misses
the object more often and leaks to similar textures.**

## 6. Honest verdict

- **For this COLMAP+3DGS task, in single-pass mode, sam3_prompt is the better choice** — it
  wins the confound-reduced metric on all 5 scenes and is at least as good on the raw metric,
  because its tighter, more multi-view-consistent masks produce better foreground reconstructions.
- **Caveat 1 (real):** sam3_prompt has a much higher object-miss rate (drops 14–27% of masks to
  black on stump/bonsai). If the goal needs reliable coverage, that matters; the agent never
  misses.
- **Caveat 2:** the agent's LLM-refined iterative path — its headline feature — was **not
  exercised** (too slow at this scale). This compares the two repos' *deterministic single-pass*
  masking only.
- **Caveat 3:** the comparison is inherently confounded (self-referential GT, different kept
  regions, the agent's 2048 round-trip, n=5 with no significance test). The confound-reduced
  metric + qualitative montages are more trustworthy than the raw PSNR ranking.

### To make a stricter claim
Run both repos at matched resolution (disable the agent's 2048 normalize, or train gsplat at
higher res), evaluate on a shared mask against true GT, exclude/branch missing-mask views
explicitly, and add per-scene error bars / more scenes. Optionally run the agent **with**
`--use-llm` on a small subset to measure its agentic path.

---
Artifacts: `comparison.md`/`comparison.csv` (raw), `fair_metrics.json` (confound-reduced),
`montages/*.png` (qualitative). Pipeline: `02_mask.py`, `03_train_eval.sh`, `04_aggregate.py`,
`05_fair_metrics.py`. Re-run: `run_all.sh` (idempotent).
