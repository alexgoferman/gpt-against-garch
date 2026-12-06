# P4v4 Report: a GPT against GARCH

Project 4 · Advanced Simulation Methods · working report · last update: 2026-12-06 (after GPU round 6: rolling GARCHs only, design picked on validation; 3.36M is the main GPT). The version before rounds 4–6 is in `report/archive_round3/`.

**Short answer (test 2016-01 → 2026-09, 132,349 industry-days).** Our main GPT (3.36M learned numbers, trained from scratch on ≤ 2010 returns) forecasts volatility better than the brief's GARCH(1,1)-t refit monthly on a rolling window: QLIKE 1.3% lower, Diebold–Mariano −5.32 (p < 0.001), better in 31 of 49 industries and worse in none. On the whole distribution (CRPS) it ties GARCH (+0.28%, p 0.15). Public Chronos, untrained, loses to GARCH on both. No model predicts direction (hit rates 0.50–0.53). Before choosing 3.36M we trained and scored two other sizes, 99K and 10.9M: 10.9M is level with 3.36M, 99K is worse.

## 1. Question and scope
**Question.** Can a GPT trained from scratch on daily industry returns forecast tomorrow's return distribution as well as GARCH(1,1)? Where does it lose, and why can't the direction be predicted?

**Models, all scored on the same industry-days:**

| Model | What it is | Role |
|---|---|---|
| Random walk (RW) | mean 0, σ of the past 252 days, normal | floor |
| GARCH(1,1)-t, rolling | refit every month on the 2,520 returns (10 years) before it | the brief's benchmark, main reference |
| GARCH(p,q)-t, rolling | same refit; each industry keeps its BIC order from ≤ 2010 (picked on validation over a monthly q search) | second benchmark |
| Chronos tiny / mini | public pretrained model (8M / 20M parameters), zero-shot | someone else's model, untrained (part a) |
| **Our GPT 3.36M (main)** | trained from scratch, 4 blocks × width 256 | our model (part b) |
| Our GPT 99K and 10.9M | the scaling fit's size and the tied best size | sizes tested before choosing 3.36M |

**Data rules.** Kenneth French 49 industry portfolios, daily, value-weighted returns (%), 1926-07 to 2026-09 (21.2 MB CSV).

| Split | Days | Returns (tokens) | Used for |
|---|---|---|---|
| Train 1926-07-01 → 2010-12-31 | 22,379 | 1,029,321 | the only data used to train the GPT or choose anything for it |
| Validation 2011-01-03 → 2015-12-31 | 1,258 | 61,642 | choices: stopping, peaks, V, the main size, the GARCH(p,q) design |
| Test 2016-01-04 → 2026-09-30 | 2,701 | 132,349 | scoring only |

**Scope and changes.**
- **GARCH only may use post-2010 days, and only past ones:** each month's fit uses the 10 years before the month, so test-period fits slide into 2011+. Nothing else learns from after 2010.
- **Removed (round 6):** the GARCHs fitted once on ≤ 2010 (`1d_garch11`, `garch_model.py`). Only rolling GARCHs remain.
- **Removed:** step 7 (SFT / chain of thought). It is not required by the brief.
- **Main model:** 3.36M (lowest validation loss of the three sizes). 99K and 10.9M stay in every table as the size comparison behind that choice.
- Training and scoring ran on the class GPU in rounds; results are in `from_gpu/roundN/`, the local `outputs/` is never overwritten.

## 2. Pipeline
| Notebook | Does | GPU round |
|---|---|---|
| `1_data` | data, tokenizer, RW, GARCH(p,q) order search on ≤ 2010 | 1 |
| `1e_garch11_rolling` | GARCH(1,1)-t refit monthly, test forecasts | 4 |
| `1f_garch_pq_rolling` | GARCH(p,q)-t with the ≤ 2010 orders, refit monthly | 5 |
| `1g_garch_q_rolling` | GARCH(1,q)-t with q by BIC each month; validation picks the GARCH(p,q) | 6 |
| `2_step_sizes` | peak learning rates | 1 |
| `3_scaling_laws` | vocabulary, 20-run grid, our fit | 1 |
| `4b_architectures` | the three shapes | 2 |
| `5b_train_bases` | trains the three GPTs | 2 |
| `6b_base_models` | GPT and Chronos forecasts, comparison | 3, 6 |
| `8_final` | final table, DM tests, σ vs \|r\| | 6 |
| `demo` | live demo of the 3.36M GPT on a CPU | local |

Settings are in `config.yaml`; each step's choices go to `outputs/choices.json` (`garch_pq`, `peaks`, `vocab_size`, `scaling`, `architectures`, `bases`), which later steps read. The single-size notebooks `4_architecture`, `5_train_base`, `6_base_model` are kept but not used.

## 3. Settings
- **Tokenizer:** one token per day. The return is divided by the industry's scale (mean |r| on ≤ 2010) and placed in one of V − 10 equal bins over ±15 scale units (V = 256, chosen in step 3). Returns get U(−0.005, 0.005)% noise first, because they are published rounded to 0.01%. Ten ids are special (`<missing>`, `<forecast>`, 8 volatility levels); after SFT was dropped only `<missing>` is used.
- **GPT:** decoder-only, context 512 days, dropout 0.1, shape 64 (width = 64 × blocks), heads = width / 64, output layer shares the token table.
- **Training (steps 2, 3, 5):** next-token cross-entropy; AdamW (0.9, 0.95, weight decay 0.1), warmup 200, cosine to peak/10, batch 64 × 512 tokens, clipping 1.0, bf16, validation every 250 steps. Stop at the first check where validation is 12% above training, then train 50% more for the plots; keep the **lowest-validation checkpoint**.
- **Forecast from the GPT:** past 512 days → softmax over the 246 return bins → exact mean, σ and quantiles of tomorrow's return.
- **GARCH:** Student-t errors, constant mean, `arch` package. Refit on the first trading day of each test month on the previous 2,520 returns; within the month σ_t is filtered daily with those parameters from returns up to t − 1. A fit that does not converge is retried with more iterations, else last month's parameters are kept (never needed: 100% converged).
- **Scores:** CRPS (99 quantiles), coverage of the 90% / 95% intervals, QLIKE, hit rate (direction), leftover clustering (share of industries where Ljung–Box on squared standardized residuals still rejects at 5%), Diebold–Mariano tests (Newey–West variance, pooled over industries and per industry).
- **Environment (round 6):** GRID A100X-10C (10 GB slice), Python 3.12.3, torch 2.15.0, numpy 2.5.5, pandas 3.1.1, scipy 1.18.1, arch 8.0.0, chronos-forecasting 2.3.2.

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
- Returns themselves show small autocorrelation (mostly lag 1 at 0.04). Volatility is persistent while direction is close to unpredictable: the reason to score distributions, not just direction.

![Figure 1. Mean autocorrelation of r, |r| and r² across the 49 industries, training data 1926–2010. Squared and absolute returns stay autocorrelated for 50+ days; returns themselves do not.](figures_r6/fig01_acf.png){full}

**GARCH(p,q) orders by BIC on ≤ 2010.** 2,401 fits (49 industries × p, q ∈ 1..7); 37 did not converge and were excluded. p = 1 everywhere; q = 1 for 3 industries, 2 for 14, 3 for 16, 4 for 7, 5 for 1, 7 for 8. These orders are used by the rolling GARCH(p,q) (§7).

**Tokenizer.** At V = 256 there are 246 bins, median width 0.119%; 0.057% of returns fall in the two outer bins.

## 5. Step 2: step sizes
10 runs (V = 1024): 2 sizes × 5 peaks, up to 6,000 steps each, each scored by its lowest validation loss.

| Peak | 148K (1 × 64) | 3.55M (4 × 256) |
|---|---|---|
| 1e-4 | 5.1262 | 5.1108 |
| 3e-4 | 5.1226 | **5.1094** |
| 1e-3 | **5.1190** | 5.1115 |
| 3e-3 | 5.1212 | 5.1168 |
| 1e-2 | 5.1261 | 5.1134 |

- **Chosen: 1e-3 for 148K, 3e-4 for 3.55M**, neither at the edge of the grid. The five peaks lie within 0.008 of each other, so the peak matters little.
- Other sizes: log(peak) interpolated in log(N): 99K → 1e-3, 3.36M → 3.1e-4, 10.9M → 3e-4.
- **What did not work:** the first stopping rule kept the checkpoint at the 12% gap. On this data the large model's validation loss is lowest at 750–1,500 steps and is about 0.22 nats worse by the time the gap is reached, so we switched to the lowest-validation checkpoint (run 2). Run 1 also lacked dequantization: bins narrower than the 0.01% rounding stayed empty and favoured V = 4096 unfairly.

![Figure 2. (a) Lowest validation loss against the peak learning rate for the two step 2 sizes (V = 1024). (b) Error per return against vocabulary size (probe 2 × 128). Open circles: chosen values.](figures_r6/fig02_steps_vocab.png){full}

## 6. Step 3: scaling laws
Round 1, 48 minutes on the A100. Every run uses the step 2 peak rule and keeps its lowest-validation checkpoint.

**3a: vocabulary.** Probe runs at 2 × 128, 4,000 steps, compared on error per return (nats), which does not depend on V: V = 256 → 1.5599, 1024 → 1.5630, 4096 → 1.5682. **Chosen: V = 256.**

**3b: the 20-run grid (V = 256).** Validation loss by size and amount of ≤ 2010 data:

| Size (blocks × width) | 1/8 (113K) | 1/4 (247K) | 1/2 (493K) | all (1.03M) |
|---|---|---|---|---|
| 37K (1 × 32) | 3.7143 | 3.7084 | 3.7036 | 3.7008 |
| 99K (1 × 64) | 3.7148 | 3.7070 | 3.7029 | 3.6962 |
| 495K (2 × 128) | 3.7123 | 3.7002 | 3.6986 | 3.6904 |
| 3.36M (4 × 256) | **3.7109** | **3.6991** | **3.6947** | 3.6842 |
| 10.9M (6 × 384) | 3.7164 | 3.7028 | 3.6964 | **3.6841** |

**Fit** (Huber loss on log L, as in Hoffmann et al.): L(N, D) = E + A/N^α + B/D^β with E = 3.660, A = 0.941, α = 0.430, B = 0.967, β = 0.257. Its best size for D = 1.03M is 12K (rule of thumb D/20: 51K); the best size seen is 10.9M.

![Figure 3. Validation loss of the 20 runs (points) and the fitted L(N, D) (lines), (a) against model size for each amount of data, (b) against data for each model size. Dashed: the fit's best size, 12K.](figures_r6/fig03_scaling.png){full}

**Finding.** The fit's best size answers how to split compute between model and data when more data can be collected. Our data is fixed and reused hundreds of times, so its 12K lies far below the sizes that do best. Hence three sizes were trained (§8): near the fit's target (99K) and the two best seen (3.36M, 10.9M).

## 7. The rolling GARCHs (steps 1e, 1f, 1g; rounds 4–6)
**Three rolling designs**, all refit monthly on the 2,520 returns before the month, 100% of fits converged:

| Notebook | Order | Fits (test) | Run time (round) |
|---|---|---|---|
| `1e` | (1,1) for every industry: the brief's benchmark | 6,321 | 51 s (4) |
| `1f` | each industry's BIC order from ≤ 2010 (fixed) | 6,321 | 65 s (5) |
| `1g` | (1,q), q ∈ 1..7 by BIC on each month's window | 44,247 | 9 min for validation + test (6) |

**Validation picks the GARCH(p,q) design** (2011–15, so the test period is never used to choose):

| Validation 2011–15 | CRPS | QLIKE | Cov90 | Cov95 | Leftover clustering |
|---|---|---|---|---|---|
| RW | 0.7161 | 1.4493 | 0.901 | 0.941 | 100% |
| GARCH(1,1) rolling | 0.70157 | 1.31256 | 0.903 | 0.952 | 45% |
| GARCH(1,q), monthly q | 0.70157 | 1.31256 | 0.903 | 0.952 | 45% |
| **GARCH(p,q), fixed ≤ 2010 orders** | **0.70156** | **1.31222** | 0.903 | 0.952 | 47% |

- **Chosen: fixed ≤ 2010 orders** (`choices.garch_pq = garch_rolling`), by a hair: QLIKE −0.03%, DM p = 0.10 against GARCH(1,1).
- **BIC on a 10-year window almost always picks (1,1):** q = 1 in all 2,940 validation industry-months and in 6,276 of 6,321 test ones (q = 2 for Guns, Paper and Soda in 45 months). So the monthly search is, in effect, the rolling GARCH(1,1). The long orders chosen on 1926–2010 come from that 85-year, 22,000-day sample, where BIC's penalty (k·ln n) is small relative to the likelihood gain (Figure 4a).
- **On test the three are level:** CRPS 0.80597–0.80600, QLIKE 1.5901–1.5905; DM of GARCH(p,q) vs GARCH(1,1): CRPS p 0.58, QLIKE p 0.43.
- **Refitting matters for leftover clustering, not for the averages:** the GARCHs fitted once on ≤ 2010 (removed in round 6) scored test CRPS 0.8064–0.8065 and QLIKE 1.597–1.598 with clustering left in 24–29% of industries; refit monthly, CRPS 0.8060, QLIKE 1.590 and 6%.
- **Persistence drifts** (Figure 4b): the median α + β falls from 0.99 (2016) to 0.965 (2022) and returns to 0.98, which a single fit on ≤ 2010 cannot follow.

![Figure 4. (a) GARCH order chosen by BIC: on 1926–2010 (one per industry) against each month's 10-year window (validation and test industry-months). (b) Persistence of the rolling GARCH(1,1), median and 10–90% range over the 49 industries.](figures_r6/fig05_rolling_garch.png){full}

## 8. Base models and the size decision (steps 4–5, notebooks 4b and 5b)
Three base GPTs, all shape 64, V = 256, context 512: near the fit's target (99K) and the two best sizes from step 3 (3.36M, 10.9M). Each trains up to 20,000 steps with the stopping rule and keeps the lowest-validation checkpoint. Round 2, 9 minutes in all.

| Size (shape) | Peak | Kept step | Gap at | Steps run | Tokens seen | Val. loss | Time |
|---|---|---|---|---|---|---|---|
| 99K (1 × 64) | 1e-3 | 3,000 | never | 20,000 | 655M | 3.6974 | 1.5 min |
| **3.36M (4 × 256)** | 3.1e-4 | 1,500 | 4,500 | 6,750 | 221M | **3.6847** | 3 min |
| 10.9M (6 × 384) | 3e-4 | 1,000 | 3,000 | 4,500 | 147M | 3.6865 | 4 min |

- The larger models learn what they can within 1,000–1,500 steps (33–49M tokens, about 30–50 passes over the training data) and then memorize; 10.9M's gap reaches 85% by step 4,500. 99K never reaches the 12% gap.
- **Decision: 3.36M is the main model.** It has the lowest validation loss (the agreed rule), matches 10.9M on the test scores (§9) with a third of the learned numbers, and clearly beats 99K. The other two sizes were trained and scored to test that choice and stay in the tables.

![Figure 5. Training and validation cross-entropy of the three base models. Open circle: kept (lowest-validation) checkpoint. Grey band: past the 12% gap, trained on only for the plot.](figures_r6/fig04_base_training.png){full}

## 9. Comparison (8_final, round 6)
Test period 2016-01 → 2026-09, the same 132,349 industry-days for every model.

| Model | CRPS | QLIKE | Cov90 | Cov95 | Hit rate | Leftover clustering |
|---|---|---|---|---|---|---|
| **GPT 3.36M (main)** | 0.8082 | **1.5686** | 0.902 | 0.951 | 0.497 | 12% |
| GPT 10.9M | **0.8053** | **1.5686** | 0.907 | 0.952 | 0.515 | 14% |
| GPT 99K | 0.8085 | 1.5737 | 0.901 | 0.949 | 0.504 | 33% |
| GARCH(1,1) rolling | 0.8060 | 1.5905 | 0.895 | 0.946 | 0.529 | **6%** |
| GARCH(p,q) rolling | 0.8060 | 1.5901 | 0.895 | 0.946 | 0.529 | **6%** |
| Chronos mini | 0.8157 | 1.6210 | 0.898 | 0.943 | 0.510 | 86% |
| Chronos tiny | 0.8188 | 1.6245 | 0.911 | 0.951 | 0.509 | 84% |
| Random walk | 0.8263 | 1.7896 | 0.905 | 0.939 | – | 100% |

![Figure 6. CRPS and QLIKE of each model as a % difference from the rolling GARCH(1,1) (negative = better), test period. Stars: pooled Diebold–Mariano test at the 5%, 1% and 0.1% levels.](figures_r6/fig06_test_scores.png){full}

**Diebold–Mariano, our GPTs against the benchmarks** (stat < 0: the GPT is better; in brackets, industries significantly better / worse out of 49):

| GPT | vs GARCH(1,1): CRPS | QLIKE | vs GARCH(p,q): CRPS | QLIKE | vs RW: CRPS |
|---|---|---|---|---|---|
| **3.36M** | +1.45 (p 0.15) [0 / 6] | **−5.32 (p < 0.001) [31 / 0]** | +1.46 (p 0.14) | −5.18 (p < 0.001) | −4.06 (p < 0.001) |
| 10.9M | −0.73 (p 0.47) [4 / 4] | −4.91 (p < 0.001) [27 / 0] | −0.70 (p 0.48) | −4.79 (p < 0.001) | −4.83 (p < 0.001) |
| 99K | +2.69 (p 0.007) [0 / 16] | −3.77 (p < 0.001) [21 / 0] | +2.73 (p 0.006) | −3.77 (p < 0.001) | −4.81 (p < 0.001) |

![Figure 7. Per-industry Diebold–Mariano statistic of each GPT against the rolling GARCH(1,1), one dot per industry; bar: median; grey band: not significant at 5%.](figures_r6/fig09_dm_industries.png){full}

**Findings.**
- **Volatility: the GPT wins.** All three sizes beat both rolling GARCHs on QLIKE (p < 0.001), each better in 21–31 of the 49 industries and worse in none.
- **Whole distribution: a tie.** On CRPS, 3.36M is 0.28% worse than GARCH(1,1) and 10.9M 0.09% better, neither significant; 99K is significantly worse (16 industries worse). Size helps up to about 3M, as in step 3.
- **Leftover clustering: GARCH is better here.** Refit monthly, GARCH leaves clustering in 6% of industries against 12–14% for the two larger GPTs. (Against the fit-once GARCHs the GPT had looked better, 24–29%.)
- **Public Chronos loses to both GARCHs** on CRPS (worse in 47–49 industries) and QLIKE (p 0.0008–0.012), and leaves clustering in 84–86% of industries. It still beats the random walk.
- **Direction is not predictable.** Every hit rate is 0.50–0.53, as expected from the near-zero autocorrelation of returns (§4).

**Diagnostics** (computed on the GPU from the saved test forecasts, `from_gpu/round6/diagnostics/`).

![Figure 8. Share of test returns inside each model's 90% and 95% intervals; dashed: nominal level.](figures_r6/fig07_coverage.png){full}

![Figure 9. (a) Reliability: share of test returns below each forecast quantile minus the quantile level, in percentage points (0 = calibrated). (b) PIT histograms, binned by 0.05 (flat at 1 = calibrated).](figures_r6/fig08_calibration.png){full}

![Figure 10. 252-day rolling mean of the daily loss difference against the rolling GARCH(1,1) (losses averaged over industries each day; below 0 = better than GARCH). Grey band: the COVID-19 crash, February–June 2020.](figures_r6/fig10_rolling.png){full}

![Figure 11. Predicted σ against realised volatility (|r|·√(π/2), unbiased for normal returns), mean over the 49 industries, 2016–2020.](figures_r6/fig11_sigma.png){full}

- **Coverage (Figure 8).** The GPT intervals are close to nominal or slightly wide (Cov90 0.90–0.91, Cov95 0.95); GARCH's slightly narrow (0.895 / 0.946).
- **Calibration (Figure 9).** GARCH is within about 1 percentage point at every quantile. The 3.36M GPT's middle quantiles sit up to 2.5 pp too low (τ ≈ 0.6).
- **Why the GPT wins QLIKE but only ties CRPS: its centre.** The 3.36M GPT's mean forecast averages −0.02% and its median 0.003%, against a realised mean of +0.056%; 52.1% of returns land above its median. GARCH's constant mean is +0.082%. QLIKE scores σ only; CRPS also pays for the misplaced centre. The 10.9M GPT's centre is right (mean 0.061%, 49.7% above its median), which is why it edges GARCH on CRPS.
- **Over time (Figure 10).** The QLIKE gain holds in almost every one-year window, 2016–2026. On CRPS both GPTs are within ±0.005 of GARCH outside 2020; in the year after the crash 10.9M is better and 3.36M worse. Chronos is worse than GARCH in nearly every window.
- **Volatility path (Figure 11).** All models track the 2018, 2019 and 2020 spikes; the random walk reacts months late. GARCH peaks highest in March 2020, the GPT a little lower.

## 10. Demo
`notebooks/demo.ipynb` loads the 3.36M checkpoint (13 MB) on a laptop CPU, forecasts one industry's next day (default: Banks, 2020-03-16), refits the rolling GARCH(1,1) for the same day, plots both distributions against the actual return, then σ over the 60 days around it. It runs in about 20 seconds. Example: on 2020-03-16 the GPT's 90% interval for Banks was −8.3% to +7.5%, GARCH's −12.2% to +12.4%; the actual return was −14.7%.

## 11. GPU runs
Class GPU, project `~/neel-p4v4`.

| Round | Steps | Run time | Results |
|---|---|---|---|
| 1 | 1, 2, 3 | 34 s, 6 s, 48 min | `from_gpu/round1/` |
| 2 | 1d, 4b, 5b | 30 s, 6 s, 9 min | `from_gpu/round2_3/` |
| 3 | 6b | 4 min | `from_gpu/round2_3/` |
| 4 | 1e (rolling GARCH(1,1)) | 51 s | `from_gpu/round4/` |
| 5 | 1f (rolling GARCH(p,q)) | 65 s | `from_gpu/round5/` |
| 6 | 1g, 6b, 8_final, diagnostics | 9 min, 20 s, 11 s | `from_gpu/round6/` |

Model files (`.pt`) and forecast files (`.parquet`) stay on the GPU machine, except the 3.36M checkpoint copied to `demo/` for the demo.

## 12. Next steps
1. **Fix the GPT's centre:** a mean-zero or GARCH-mean adjustment of the forecast distribution (shift the bins so the forecast mean matches the training mean) should move 3.36M's CRPS from a tie to a small win without touching σ. Expected: CRPS about 0.3% lower, from Figure 9 and the centre numbers.
2. **More data per token:** pool individual stocks (or more portfolio sets) so the model sees new data instead of repeating 1M tokens 30+ times; step 3 says larger models then help.
3. **Rolling or expanding retraining of the GPT** (as GARCH is refit) to follow the drift in persistence seen in Figure 4b.
4. **Fine-tuning public Chronos** on ≤ 2010 returns (the brief's other option for part b), to compare with training from scratch.

## Appendix: where things are
| What | Where (in `P4v4/`) |
|---|---|
| This report | `report/P4v4_report.md`, `.pdf`; figures `report/figures_r6/` (`report/make_figures_r6.py`) |
| Earlier version | `report/archive_round3/` |
| Size decision for the team | `SIZE_DECISION.md`, `.pdf` |
| Settings | `config.yaml` |
| GPU results | `from_gpu/round1/` … `from_gpu/round6/` |
| Demo | `notebooks/demo.ipynb`, `demo/gpt_base_3.36M.pt` |
