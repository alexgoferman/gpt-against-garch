# P4v4 Report: a GPT against GARCH

Project 4 · Advanced Simulation Methods · current architecture and scope · last update: 2026-12-06 (after GPU rounds 2 and 3: base models trained and scored)

**Short answer so far (test 2016–2026).** Our GPT trained from scratch matches GARCH on the whole forecast distribution (CRPS: 10.9M slightly better, 3.36M slightly worse, neither significant) and beats both GARCHs clearly on volatility (QLIKE, p < 0.0001), leaving less volatility clustering unexplained. Public Chronos loses to both GARCHs. No model predicts direction (hit rates 50–53%).

## 1. Question and scope
**Question.** Can a GPT trained from scratch on daily industry returns forecast tomorrow's return distribution as well as GARCH? Where does it lose, and why can't the direction be predicted?

**Five models, all scored on the same industry-days:**

| Model | What it is | Role |
|---|---|---|
| Random walk (RW) | σ of the past 252 days, normal, mean 0 | floor |
| GARCH(1,1)-t | order (1,1) for every industry | simple benchmark |
| GARCH(p,q)-t | p, q ∈ {1..7} chosen by BIC for each industry | main benchmark |
| Chronos tiny / mini | public pretrained model (8M / 20M parameters), zero-shot | someone else's GPT (part a) |
| Our GPT | trained from scratch, three sizes: 99K, 3.36M, 10.9M | our model (part b) |

**Data rules.** Kenneth French 49 industry portfolios, daily, value-weighted returns (%), 1926-07 to 2026-09.

| Split | Days | Returns (tokens) | Used for |
|---|---|---|---|
| Train 1926-07-01 → 2010-12-31 | 22,379 | 1,029,321 | the only data used to estimate or train anything |
| Validation 2011-01-03 → 2015-12-31 | 1,258 | 61,642 | choices (stopping, peaks, V, a main model) |
| Test 2016-01-04 → 2026-09-30 | 2,701 | 132,349 | scoring only |

**Scope.**
- Runs stop at the base model (step 6). Fine-tuning (step 7, SFT / chain of thought) is on hold because there is no chain-of-thought data.
- Every model is compared with every other one, with Diebold–Mariano tests against GARCH(p,q), GARCH(1,1) and RW.
- Training runs happen on the class GPU in rounds. Results come back to `from_gpu/roundN/`; the local `outputs/` is never overwritten.

## 2. Architecture
![Where each part stands (2026-12-06)](../end_to_end_flow_status.png){full}

![Notebooks and what each saves, after the size decision](../project_structure_after_decision.png){full}

| Notebook | Does | Status | GPU run |
|---|---|---|---|
| `1_data` | data, tokenizer, RW and GARCH(p,q) | **done** | round 1 |
| `1d_garch11` | GARCH(1,1) and its comparison | **done** | round 2 |
| `2_step_sizes` | peak learning rates | **done** | round 1 |
| `3_scaling_laws` | vocabulary, grid, fit | **done** | round 1 |
| `4b_architectures` | the three shapes | **done** | round 2 |
| `5b_train_bases` | trains the three GPTs | **done** | round 2 |
| `6b_base_models` | forecasts, one table | **done** | round 3 |
| `7_sft_and_cot` | fine-tuning | on hold | – |
| `8_final` | final table | built | later |

What each notebook saves in `outputs/` is shown in the structure diagram above. The original single-size notebooks `4_architecture`, `5_train_base` and `6_base_model` are kept but not used. Settings are in `config.yaml`; each step's choices go to `outputs/choices.json`, which later steps read.

## 3. Settings
- **Tokenizer:** one token per day. The return is divided by the industry's scale and placed in one of V − 10 equal bins over ±15 scale units (V = 256, chosen in step 3). Returns get U(−0.005, 0.005)% noise first, because they are published rounded to 0.01%.
- **GPT:** decoder-only, context 512 days, dropout 0.1, shape 64 (width = 64 × blocks).
- **Training (steps 2, 3, 5):** AdamW (0.9, 0.95, weight decay 0.1), warmup 200, cosine schedule, batch 64, validation every 250 steps.
  - Stop at the first check where validation is 12% above training, then train 50% more steps for the plots.
  - The model kept is the **lowest-validation checkpoint**.
- **Forecast from the GPT:** past 512 days → softmax over the next token → exact mean, σ and quantiles.
- **GARCH:** Student-t errors, constant mean, fitted once on ≤ 2010 and filtered forward with fixed parameters (σ_t uses returns up to t − 1).
- **Scores:** CRPS, coverage of the 90% / 95% intervals, QLIKE, hit rate (direction), leftover clustering (Ljung–Box on squared standardized residuals), Diebold–Mariano tests (Newey–West, pooled and per industry).
- **Environment:** class GPU, GRID A100X-10C (10 GB slice). Python 3.12.3, torch 2.15.0, numpy 2.5.5, pandas 3.1.1, arch 8.0.0 (`from_gpu/round1/outputs/environment.txt`).

## 4. Step 1: data and baselines
**Volatility clustering (≤ 2010).** Mean autocorrelation across the 49 industries:

| Lag | r | \|r\| | r² |
|---|---|---|---|
| 1 | 0.038 | 0.317 | 0.252 |
| 5 | 0.006 | 0.266 | 0.174 |
| 10 | 0.012 | 0.230 | 0.129 |
| 20 | 0.010 | 0.208 | 0.100 |
| 50 | −0.006 | 0.175 | 0.076 |

- Ljung–Box on r² (lags 5, 10, 20) and the ARCH-LM test reject at 5% for **all 49** industries.
- Returns themselves show small autocorrelation (96–100% of industries reject, mostly lag 1 at 0.04).
- So volatility is strongly persistent while direction is close to unpredictable: the reason for scoring distributions, not just direction.

![Figure 1. Mean autocorrelation of r, |r| and r² across the 49 industries, training data 1926–2010. Squared and absolute returns stay autocorrelated for 50+ days; returns themselves do not.](figures/fig01_acf.png){full}

**GARCH(p,q) orders by BIC (≤ 2010).** 2,401 fits (49 industries × 49 orders); 37 did not converge (5 industries) and were excluded. p = 1 everywhere:

| q | 1 | 2 | 3 | 4 | 5 | 7 |
|---|---|---|---|---|---|---|
| industries | 3 | 14 | 16 | 7 | 1 | 8 |

**Tokenizer.** At V = 256 there are 246 bins, median width 0.119%, and 0.057% of returns fall in the two outer bins.

**Check.** The round 1 orders, splits and tokenizer table are identical to the earlier (Colab) run.

## 5. Step 2: step sizes
10 runs (V = 1024): 2 sizes × 5 peaks, up to 6,000 steps each. Each run is scored by its lowest validation loss.

| Peak | 148K (1 × 64) | 3.55M (4 × 256) |
|---|---|---|
| 1e-4 | 5.1262 | 5.1108 |
| 3e-4 | 5.1226 | **5.1094** |
| 1e-3 | **5.1190** | 5.1115 |
| 3e-3 | 5.1212 | 5.1168 |
| 1e-2 | 5.1261 | 5.1134 |

- **Chosen: 1e-3 for 148K, 3e-4 for 3.55M** (lowest validation, neither at the edge of the grid).
- All five peaks lie within 0.008 of each other at each size, so the peak matters little.
- Other sizes: log(peak) interpolated in log(N) between the two, fixed outside them: 99K → 1e-3, 495K → 6.3e-4, 3.36M → 3.1e-4, 10.9M → 3e-4.
- **Why the lowest-validation checkpoint is kept.** The large model's validation is lowest at steps 750–1,500 and then rises as it memorizes. The 12% gap (about 0.6 nats on a 5-nat loss) comes 2,000–3,000 steps later, when validation is about 0.22 nats worse than its lowest.

![Figure 2. (a) Lowest validation loss against the peak learning rate for the two step 2 sizes (V = 1024). (b) Error per return against vocabulary size (probe 2 × 128). Open circles: chosen values.](figures/fig02_steps_vocab.png){full}

## 6. Step 3: scaling laws
Round 1, 48 minutes on the A100. Every run uses the step 2 peak rule and keeps its lowest-validation checkpoint.

**3a: vocabulary.** Probe runs at 2 × 128, 4,000 steps. Compared on error per return (nats), which does not depend on V:

| V | Parameters | Validation loss | Error per return |
|---|---|---|---|
| **256** | 495,104 | 3.6933 | **1.5599** |
| 1024 | 593,408 | 5.1127 | 1.5630 |
| 4096 | 986,624 | 6.5116 | 1.5682 |

**Chosen: V = 256.**

**3b: the 20-run grid (V = 256).** Validation loss by size and amount of ≤ 2010 data:

| Size (blocks × width) | 1/8 (113K) | 1/4 (247K) | 1/2 (493K) | all (1.03M) |
|---|---|---|---|---|
| 37K (1 × 32) | 3.7143 | 3.7084 | 3.7036 | 3.7008 |
| 99K (1 × 64) | 3.7148 | 3.7070 | 3.7029 | 3.6962 |
| 495K (2 × 128) | 3.7123 | 3.7002 | 3.6986 | 3.6904 |
| 3.36M (4 × 256) | **3.7109** | **3.6991** | **3.6947** | 3.6842 |
| 10.9M (6 × 384) | 3.7164 | 3.7028 | 3.6964 | **3.6841** |

- More data always helps; bigger models help once there is enough data, and the gain stops around 3M (10.9M only ties 3.36M with all the data).
- The models see the training data 143–2,321 times; all 20 runs lie within 3.684–3.716.

**Fit** (Huber loss on log L, many starting points, as in Hoffmann et al.): L(N, D) = E + A/N^α + B/D^β with E = 3.660, A = 0.941, α = 0.430, B = 0.967, β = 0.257.

| Size rule | N |
|---|---|
| Fit's best size (α·A/N^α = β·B/D^β), D = 1.03M | 12,232 |
| Rule of thumb D/20 | 51,466 |
| Best size seen in the runs | 10,942,464 |

![Figure 3. Validation loss of the 20 runs (points, lowest-validation checkpoint) and the fitted L(N, D) (lines), (a) against model size for each amount of data, (b) against data for each model size. Dashed: the fit's best size, 12K.](figures/fig03_scaling.png){full}

**Finding.** The fit's best size answers how to split compute between model size and data when more data can be collected. Our data is fixed and reused hundreds of times, so its 12K lies far below the sizes that do best. So three sizes were trained (§8): the fit's target and the two best seen.

## 7. GARCH(1,1) against GARCH(p,q)
Notebook `1d_garch11` (code `garch_model.fit_fixed`), run on the GPU in round 2; the numbers match the earlier local test exactly.

**Fit on ≤ 2010.** 49 / 49 converge (Telcm after a retry with more iterations). BIC itself picks (1,1) for 3 industries; for the other 46, GARCH(1,1)'s BIC is higher by a median of 20.8 (max 109.4). GARCH(1,1) estimates a slightly higher persistence than GARCH(p,q) in most industries (Figure 4).

![Figure 4. (a) BIC cost of forcing order (1,1), for the 46 industries where BIC chose a longer order. (b) Persistence of the fitted variance process, one point per industry; the line is equality.](figures/fig05_garch11.png){full}

| Split | Model | CRPS | DM vs GARCH(p,q): CRPS | DM: QLIKE | Leftover clustering |
|---|---|---|---|---|---|
| Validation 2011–15 | RW | 0.7161 | | | 100% |
| | GARCH(p,q) | 0.7020 | | | 49% |
| | GARCH(1,1) | **0.7017** | −1.96 (p 0.050) | p 0.52 | 33% |
| Test 2016+ | RW | 0.8263 | | | |
| | GARCH(p,q) | 0.8065 | | | 29% |
| | GARCH(1,1) | **0.8064** | p 0.85 | p 0.23 | 24% |

- Both GARCHs clearly beat the random walk.
- Between them the difference is tiny: GARCH(1,1) is marginally better on validation CRPS (borderline) and level on test. The extra lags chosen by BIC improve the fit on ≤ 2010 but not the forecasts.
- Leftover clustering = share of industries where Ljung–Box on squared standardized residuals still rejects at 5% (lower is better).

## 8. Base models (steps 4–5, notebooks 4b and 5b)
Three base GPTs, all shape 64, V = 256, context 512: the fit's target (99K) and the two best sizes from step 3 (3.36M, 10.9M). 5b trains each up to 20,000 steps with the stopping rule above and keeps the lowest-validation checkpoint. Round 2, 9 minutes in all.

| Size (shape) | Peak | Kept step | Gap at | Steps run | Val. loss | Time |
|---|---|---|---|---|---|---|
| 99K (1 × 64) | 1e-3 | 3,000 | never | 20,000 | 3.6974 | 1.5 min |
| 3.36M (4 × 256) | 3.1e-4 | 1,500 | 4,500 | 6,750 | **3.6847** | 3 min |
| 10.9M (6 × 384) | 3e-4 | 1,000 | 3,000 | 4,500 | 3.6865 | 4 min |

- The validation losses repeat step 3 within 0.0025 (3.6962, 3.6842, 3.6841 there), and 3.36M and 10.9M are again nearly tied.
- The larger models learn what they can within 1,000–1,500 steps and then memorize: 10.9M's gap reaches 85% by step 4,500. The 99K model never reaches the 12% gap.
- **By validation (the agreed rule), 3.36M is the best base model.** Naming it the main model is for the team to confirm (`SIZE_DECISION.pdf`).

![Figure 5. Training and validation cross-entropy of the three base models. Open circle: kept (lowest-validation) checkpoint. Grey band: past the 12% gap, trained on only for the plot; the 99K model never reaches it.](figures/fig04_base_training.png){full}

## 9. Comparison (step 6, notebook 6b)
Test period 2016-01 → 2026-09, the same 132,349 industry-days for every model. Round 3, 4 minutes.

| Model | CRPS | QLIKE | Cov90 | Cov95 | Hit rate | Leftover clustering |
|---|---|---|---|---|---|---|
| GPT 10.9M | **0.8053** | 1.5686 | 0.907 | 0.952 | 0.515 | 14% |
| GARCH(1,1) | 0.8064 | 1.5979 | 0.894 | 0.947 | 0.529 | 24% |
| GARCH(p,q) | 0.8065 | 1.5966 | 0.894 | 0.947 | 0.529 | 29% |
| GPT 3.36M | 0.8082 | **1.5686** | 0.902 | 0.951 | 0.497 | **12%** |
| GPT 99K | 0.8085 | 1.5737 | 0.901 | 0.949 | 0.504 | 33% |
| Chronos mini | 0.8157 | 1.6210 | 0.898 | 0.943 | 0.510 | 86% |
| Chronos tiny | 0.8188 | 1.6245 | 0.911 | 0.951 | 0.509 | 84% |
| Random walk | 0.8263 | 1.7895 | 0.905 | 0.939 | – | 100% |

![Figure 6. CRPS and QLIKE of each model as a % difference from GARCH(p,q) (negative = better), test period. Stars: pooled Diebold–Mariano test against GARCH(p,q) at the 5%, 1% and 0.1% levels.](figures/fig06_test_scores.png){full}

**Diebold–Mariano, our GPTs against the benchmarks** (stat < 0: the GPT is better; share of industries where the GPT is significantly better / worse):

| GPT | vs GARCH(p,q): CRPS | QLIKE | vs GARCH(1,1): CRPS | QLIKE | vs RW: CRPS |
|---|---|---|---|---|---|
| 10.9M | −1.10 (p 0.27) | −5.52 (p < 0.001), 69% / 0% | −1.11 (p 0.27) | −5.89 (p < 0.001) | −4.83 (p < 0.001) |
| 3.36M | +1.17 (p 0.24) | −6.21 (p < 0.001), 78% / 0% | +1.18 (p 0.24) | −6.72 (p < 0.001) | −4.06 (p < 0.001) |
| 99K | +2.42 (p 0.016) | −5.80 (p < 0.001), 55% / 0% | +2.39 (p 0.017) | −5.76 (p < 0.001) | −4.81 (p < 0.001) |

![Figure 7. Per-industry Diebold–Mariano statistic of each GPT against GARCH(p,q), one dot per industry (49); bar: median; grey band: not significant at 5% (|DM| < 1.96). Counts: industries where the GPT is significantly better / worse.](figures/fig09_dm_industries.png){full}

**Findings.**
- **Volatility: the GPTs win.** All three beat both GARCHs on QLIKE (p < 0.001), each better in 27–38 of the 49 industries and worse in none (Figure 7). They also leave less clustering in the residuals (12–14% of industries for the two larger GPTs against 24–29% for GARCH).
- **Whole distribution: a tie with GARCH.** On CRPS, 10.9M is slightly better and 3.36M slightly worse than either GARCH, neither significant. Per industry, 10.9M is better in 9 and worse in 1; 3.36M is better in none and worse in 5. The 99K model (the scaling fit's size) is significantly worse (14 industries worse). So size matters up to about 3M, as in step 3.
- **Public Chronos loses to both GARCHs** on CRPS (p < 0.001) and QLIKE (p 0.004–0.06) and leaves clustering in 84–86% of industries. It still beats the random walk.
- **Direction is not predictable.** Every hit rate is 0.50–0.53, as expected from the near-zero return autocorrelation (§4).
- **The two GARCHs stay level** (§7).

**Diagnostics** (computed on the GPU from the saved test forecasts, `from_gpu/round2_3/diagnostics/`).

![Figure 8. Share of test returns inside each model's 90% and 95% intervals; dashed: nominal level.](figures/fig07_coverage.png){full}

![Figure 9. (a) Reliability: share of test returns below each forecast quantile minus the quantile level, in percentage points (0 = calibrated). (b) PIT histograms, binned by 0.05 (flat at 1 = calibrated).](figures/fig08_calibration.png){full}

![Figure 10. 252-day rolling mean of the daily loss difference against GARCH(p,q) (losses averaged over industries each day; below 0 = better than GARCH). Grey band: the COVID-19 crash, February–June 2020.](figures/fig10_rolling.png){full}

![Figure 11. Predicted σ against realised volatility (|r|·√(π/2), unbiased for normal returns), mean over the 49 industries, 2016–2020.](figures/fig11_sigma.png){full}

- **Coverage (Figure 8).** The GPT intervals are slightly wide (Cov90 0.90–0.91, Cov95 0.95), GARCH's slightly narrow (0.894 / 0.947).
- **Calibration (Figure 9).** GARCH, the GPT and Chronos are all within about 2.5 percentage points of calibrated at every quantile; the random walk is far off (its PIT is hump-shaped: too wide in calm periods). The GPT's middle quantiles sit slightly too low (up to 2.5 pp below at τ ≈ 0.6), so it places the centre of the distribution a little too far left. This costs it on CRPS, which scores the whole distribution, but not on QLIKE, which scores σ only. It is the likely reason the GPT wins on QLIKE but only ties on CRPS.
- **Over time (Figure 10).** The QLIKE gain over GARCH holds in almost every one-year window, 2016–2026, and is largest in windows that include the 2020 crash. The CRPS gain of 10.9M comes mostly from windows covering 2020; elsewhere both GPTs are within about ±0.005 of GARCH. Chronos is worse than GARCH in nearly every window.
- **Volatility path (Figure 11).** All models track the 2018, 2019 and 2020 volatility spikes; the random walk reacts a year late. GARCH peaks highest in March 2020, the GPT and Chronos a little lower.

The final table over every saved forecast (`8_final`) adds nothing new while fine-tuning is on hold; it would repeat this table.

## 10. GPU runs
Class GPU, user `student01`, project `~/neel-p4v4`; 1,000 credits for the group at 16 per hour.

| GPU round | Steps | When | Run time | Status |
|---|---|---|---|---|
| 1 | 1, 2, 3 | 2026-12-04 | 34 s, 6 s (runs reused), 48 min | **done** (`from_gpu/round1/`) |
| 2 | 1d, 4b, 5b | 2026-12-06 | 30 s, 6 s, 9 min | **done** (`from_gpu/round2_3/`) |
| 3 | 6b | 2026-12-06 | 4 min | **done** (`from_gpu/round2_3/`) |

Rounds 2 and 3 ran back to back, so their results came back together. Model files (`.pt`) and forecast files (`.parquet`) stay on the GPU machine. How to run a round: `GPU_RUN_GUIDE.pdf`.

## 11. Open questions and next steps
1. **Main model** (team): confirm 3.36M (lowest validation), or report all three as a size comparison.
2. **How the report presents the scaling fit:** proposed as a finding that Chinchilla's best size (12K) does not carry over when data is fixed and reused; the 99K model is the evidence.
3. **Why the GPT wins on QLIKE but only ties on CRPS:** Figures 9 and 10 point to a slightly low centre of the GPT's distribution and to 2020 carrying most of the CRPS difference. A check of the GPT's forecast mean against the realised mean would confirm it.
4. Fine-tuning stays on hold; reassess now that the base models are in.

## Appendix: where things are
| What | Where (in `P4v4/`) |
|---|---|
| This report | `report/P4v4_report.md`, `.pdf` |
| Size decision for the team | `SIZE_DECISION.md`, `.pdf` |
| Diagrams | `end_to_end_flow_status.png`, `project_structure_after_decision.png`, `end_to_end_flow_garch11.png` |
| GPU guide | `GPU_RUN_GUIDE.md`, `.pdf` |
| Settings | `config.yaml` |
| GPU results | `from_gpu/round1/` (steps 1–3), `from_gpu/round2_3/` (1d, 4b, 5b, 6b) |
| Earlier reports (P4v3 / run 1) | `report/results_v2.pdf`, `report/run1_results.pdf`, `report/work_done_report.pdf` |
