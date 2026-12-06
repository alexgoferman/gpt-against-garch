# GPT vs GARCH: base model size decision

Run 2 (P4v4) · for team discussion · 2026-12-04

> **Decided (2026-12-06):** 3.36M is the main model (lowest validation loss; same test scores as 10.9M at a third of the size). Step 7 (fine-tuning) was removed, and GARCH is now refit monthly on a rolling window (1e–1g); the fit-once GARCH(1,1) of notebook 1d was removed. This memo is kept as the record of the options before the decision; final numbers are in `report/P4v4_report.pdf`.

## The decision
We must choose the size of our from-scratch base GPT before steps 4–6. The proposal is to train three sizes (99K, 3.36M and 10.9M parameters) and compare them. The scaling-law fit on ≤2010 data points to a tiny model (12K parameters; the smallest we can build is 99K), while the step 3 runs show larger models doing slightly better. Every later result, including the headline comparison with GARCH, depends on this choice.

**Status:** steps 1–3 are finished on the class GPU (V = 256 tokens). Step 7 (fine-tuning) is on hold. Nothing for steps 4–6 has been trained yet. A second benchmark, the plain GARCH(1,1)-t for all 49 industries, is built and tested locally (notebook 1d; 49/49 fits converge) and runs on the GPU in round 2.

## How steps 2 and 3 were decided
These choices are fixed. They feed the size decision but are not part of it.

**Step 2: step sizes (peak learning rate).**
- 10 runs: 2 sizes (148K = 1 × 64, 3.55M = 4 × 256) × 5 peaks {1e-4, 3e-4, 1e-3, 3e-3, 1e-2}, V = 1024, up to 6,000 steps.
- Rule: each run keeps its lowest-validation checkpoint, and the peak with the lowest validation wins.
- Result: **1e-3 for 148K, 3e-4 for 3.55M**, neither at the edge of the grid. At each size all five peaks are within 0.008, so the peak matters little.
- Other sizes: log(peak) is interpolated in log(N) between the two, and held fixed outside them. This gives 99K → 1e-3, 495K → 6.3e-4, 3.36M → 3.1e-4, 10.9M → 3e-4.
- One change came out of step 2: keep the lowest-validation checkpoint, not the one at the 12% gap. On this data 12% is about 0.6 nats, and by then the large model's validation was about 0.22 nats worse than its lowest.

**Step 3a: vocabulary.** Three probe runs at 2 × 128 (4,000 steps) with V = 256, 1024 and 4096. They are compared on error per return (nats), which does not depend on V. Result: 1.5599 / 1.5630 / 1.5682, so **V = 256**.

**Step 3b: scaling grid and fit.**
- 20 runs at V = 256: 5 sizes (37K to 10.9M) × 4 data amounts (1/8, 1/4, 1/2, all of ≤2010), up to 8,000 steps each, with the step 2 peak rule. Each run keeps its lowest-validation checkpoint. The step took 48 min on the A100.
- L(N, D) = E + A/N^α + B/D^β is fitted to the 20 validation losses (Huber loss on log L, many starting points, as in Hoffmann et al.).
- The best size comes from the fit: the N where α·A/N^α = β·B/D^β. This gives 12,232 for D = 1.03M. For comparison, the D/20 rule of thumb gives 51K, and the best size seen in the runs is 10.9M.

## The three candidate sizes
3.36M and 10.9M are tied on validation, and both beat 99K by 0.012. All three use V = 256, a 512-day context and shape 64 (width ÷ blocks). Shape = blocks × width; val. loss = validation loss with all the data (lower is better); error/return in nats; step 3 run time on the A100.

| Size | Shape | Parameters | Val. loss | Error/return | Peak LR | Step 3 run | Step 5 est. |
|---|---|---|---|---|---|---|---|
| 99K | 1 × 64 | 99,264 | 3.6962 | 1.5628 | 1e-3 | 62 s | ~5 min |
| 3.36M | 4 × 256 | 3,356,160 | 3.6842 | 1.5508 | 3.1e-4 | 385 s | ~10–20 min |
| 10.9M | 6 × 384 | 10,942,464 | 3.6841 | 1.5508 | 3e-4 | 494 s | ~10–40 min |

Why each is a candidate:
- **99K:** what the scaling-law fit asks for (12K target, the smallest buildable shape).
- **3.36M:** ties the best for a third of the cost of 10.9M. Step 2 tuned the learning rate at this size (3.55M).
- **10.9M:** lowest validation loss of all 20 runs. Same rule as run 1 (best size seen).

The whole 20-run grid (5 sizes × 4 data amounts) spans only 3.684–3.716, so the differences between sizes are small. Step 5 times are estimates scaled from the step 3 runs.

## Why the fit and the runs disagree
The fit answers a different question: how to split a compute budget between model size and data, assuming more data can always be collected. Our data is fixed, so its "best size" is not the size with the lowest error.

- **The fit.** L(N, D) = E + A/N^α + B/D^β with E 3.660, A 0.94, α 0.43, B 0.97, β 0.26. Its best size is where growing the model helps as much as adding data: 12,232 parameters for our D = 1.03M daily tokens.
- **The runs.** With all the data, loss falls as the model grows: 3.7008 (37K), 3.6962 (99K), 3.6904 (495K), 3.6842 (3.36M), 3.6841 (10.9M).
- **The cause.** Chinchilla assumes each token is seen about once. Our history up to 2010 is all there is, so the models went through it 143–2,321 times, with early stopping keeping the lowest-validation checkpoint.
- **Flat surface.** Daily returns are mostly noise, so all 20 runs land within 0.03 of each other. Small loss gaps decide the ranking.
- **Run 1 had the same problem.** Its fit gave 12 parameters, and the best size seen (4.3M) was used. This time 12K falls inside the notebook's "too far from the trained sizes" guard (÷10 to ×10), so the guard does not catch it.

## Why it matters
The base model is what we put up against GARCH, so its size shapes the project's main answer.
- **Headline result.** Step 6 scores the base GPT against the random walk, GARCH(1,1), GARCH(p,q) and public Chronos on 2016–2026 (CRPS, coverage, QLIKE, Diebold–Mariano tests against both GARCHs and the random walk).
- **Credibility.** The report must justify the size, whether it follows the fit or overrules it with the runs.
- **Fairness.** If several sizes are trained, any "main" model must be picked on validation (2011–2015), never on test scores. Picking on test would be data snooping.
- **Consistency.** Run 1 used the best size seen. A different rule now needs a stated reason.
- **Cost.** All three sizes take about 1–2 GPU hours (16–32 credits at 16 per hour) on a machine the group shares.

## Effect on later steps and project scope
Training all three adds about an hour of GPU time and one size comparison to the report, and leaves steps 1–3 untouched.

| Step / area | One size: 99K (follow the fit) | One size: 3.36M or 10.9M (follow the runs) | All three sizes (proposal) |
|---|---|---|---|
| 4 Architecture | Notebook 4 as it is (fit's target) | Set `target_N` in config | New notebook 4b: three architectures from a size list |
| 5 Train base model | 1 run, ~5 min | 1 run, ~10–40 min | 3 runs in 5b, ~30–60 min |
| 6 Base model vs RW / GARCH(1,1) / GARCH(p,q) / Chronos | 1 GPT forecast file | 1 GPT forecast file | 3 GPT forecast files in 6b; Chronos once; one table |
| 7 Fine-tuning (on hold) | Starts from 99K | Starts from the chosen size | Needs a rule for which base(s) to fine-tune, or all three |
| 8 Final comparison | 1 GPT row | 1 GPT row | 3 GPT rows (picks up every saved forecast) |
| Report | Must explain why a tiny model was accepted | Must explain why the fit was overruled | Adds a size comparison; the fit's limit becomes a finding |
| GPU time (steps 4–6) | ~30–65 min | ~35–90 min | ~1–2 h |
| Risk | Weak base model may lose to GARCH for size reasons | Choice can look arbitrary (tie) | Main model must be named by validation, before test scores |

## Project structure after this decision
The three-size runs sit beside the original notebooks 4–6, which stay unchanged. GARCH(1,1) is a fourth baseline beside RW, GARCH(p,q) and Chronos. Each size gets its own run folder and forecast file, named by its parameter count.

![Notebooks (boxes) and what each saves; tags show status. Rounds = class GPU runs.](archive_round3/project_structure_after_decision.png){full}

GPU rounds: round 2 = 4b + 5b (plus GARCH(1,1), seconds), round 3 = 6b. GARCH(1,1) does not depend on the size decision: it is fitted on ≤2010 like GARCH(p,q) and enters every comparison. Open naming question: keep one notebook per step looping over the sizes (4b, 5b, 6b), or split into one notebook per size (4a–4c, 5a–5c, 6a–6c) plus a comparison notebook.

## What the team needs to agree on
1. **One model or three.** Report three base models as a size comparison, or name one main model?
2. **The rule for a main model, fixed before any test score is seen.** Lowest validation (10.9M), smallest within the tie (3.36M), or follow the fit (99K).
3. **How the report presents the fit.** Proposed: as a finding that Chinchilla's best size does not carry over when data is fixed and reused many times.
4. **Notebook layout.** One notebook per step looping over sizes (4b–6b, built and tested), or one per size (4a–6c).
5. **GPU time.** About 1–2 hours on the shared machine; agree when to run so nobody turns it off mid-run.
6. **Fine-tuning (step 7).** It stays on hold. Its "worked" version needs no outside chain-of-thought data: its in-between step is the next 5 days' volatility level, computed from our own returns.
