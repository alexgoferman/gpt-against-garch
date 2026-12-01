# P4v3 Run 1: Results Before the Current Run

Stock returns, a GPT against GARCH · results of run 1 (code before 2026-11-29 changes) · files in `outputs_run1/`

## 1. Summary
- **What run 1 is:** the first full end-to-end run of P4v3 on Colab (T4 GPU), steps 1 to 8, on all 49 value-weighted industries. Train ≤ 2010, validation 2011–2015, test 2016-01-04 to 2026-09-30.
- **Settings that differ from the current run:** no dequantization noise; classic early stopping (patience 6 checks) instead of the 12% gap rule; step-size grid {1e-4, 3e-4, 1e-3, 3e-3}, without 1e-2.
- **Model chosen:** V = 4096, width 256, 4 blocks, 4 heads, context 512, N = 4,339,200, peak learning rate 3e-4.
- **Headline:** the SFT (answers-only) GPT **ties GARCH**: CRPS 0.8073 vs 0.8065 (DM p = 0.29), QLIKE 1.5988 vs 1.5966 (p = 0.78), coverage 90.2% / 94.9%. It beats the random walk and both public Chronos models. No model predicts direction (hit rates 0.51–0.53).
- **Known problems** (fixed for the current run, §9): V = 4096 won through a data-rounding artifact. The small model's best peak was at the edge of the grid. The worked-SFT forecast was not produced.

## 2. Step 1: data and baselines
| Split | First day | Last day | Days | Observed returns (tokens) |
|---|---|---|---|---|
| train | 1926-07-01 | 2010-12-31 | 22,379 | 1,029,321 |
| val | 2011-01-03 | 2015-12-31 | 1,258 | 61,642 |
| test | 2016-01-04 | 2026-09-30 | 2,701 | 132,349 |

**Volatility clustering (≤ 2010):** mean autocorrelation across industries. Ljung–Box on r² and the ARCH-LM test reject for every industry.

| Series | lag 1 | lag 50 |
|---|---|---|
| \|r\| | 0.32 | 0.18 |
| r² | 0.25 | 0.08 |
| r | 0.04 | ≈ 0 |

**GARCH(p,q)-t orders by BIC on ≤ 2010:** p = 1 for all 49 industries; q varies:

| q | 1 | 2 | 3 | 4 | 5 | 7 |
|---|---|---|---|---|---|---|
| industries | 3 | 14 | 16 | 7 | 1 | 8 |

**Tokenizer:** bins span ±15 × industry scale.
- Median bin width: 0.119% (V = 256), 0.029% (V = 1024), 0.007% (V = 4096).
- Share of returns in the two outer bins: about 0.05%.
- Returns are published rounded to 0.01%, so at V = 4096 a median of 29% of bins in the busy middle of each industry's distribution (max 56%) can never be used.

![Volatility clustering in the training data](../outputs_run1/1_data/acf.png)

## 3. Step 2: step sizes (V = 1024, 2,000-step runs)
| N | width × blocks | 1e-4 | 3e-4 | 1e-3 | 3e-3 | picked |
|---|---|---|---|---|---|---|
| 148,416 | 64 × 1 | 5.1382 | 5.1245 | 5.1204 | **5.1181** | 3e-3 (edge of grid) |
| 3,552,768 | 256 × 4 | 5.1101 | **5.1036** | 5.1061 | 5.1127 | 3e-4 |

Entries are validation loss.
- Differences are small, 0.02 at most.
- The small model was still improving at the largest peak, so the true best may be higher. This is why 1e-2 was added for the current run.
- Peaks for other sizes are interpolated on log N between the two picks.

![Learning-rate sweep](../outputs_run1/2_step_sizes/sweep.png)

## 4. Step 3: vocabulary and scaling laws
**Vocabulary** (probe 128 × 2). NLL is per return in nats, so it is comparable across V.

| V | N | best step | cross-entropy | NLL |
|---|---|---|---|---|
| 256 | 495,104 | 3,500 | 3.690 | 1.556 |
| 1024 | 593,408 | 1,500 | 5.116 | 1.566 |
| 4096 | 986,624 | 1,750 | 6.278 | **1.334** |

V = 4096 won by 0.22 nats, far more than the 256-vs-1024 difference. That gain comes from the 0.01% rounding: finer bins let the model learn which bins are empty, which says nothing about future returns. The current run adds noise to remove it.

**N × D grid** (V = 4096). Entries are best validation cross-entropy.

| N \ data share | 12.5% | 25% | 50% | 100% |
|---|---|---|---|---|
| 160,224 (32 × 1) | 6.612 | 6.553 | 6.494 | 6.344 |
| 345,024 (64 × 1) | 6.625 | 6.558 | 6.493 | 6.350 |
| 986,624 (128 × 2) | 6.654 | 6.539 | 6.448 | 6.282 |
| 4,339,200 (256 × 4) | 6.600 | 6.526 | 6.438 | **6.260** |
| 12,417,024 (384 × 6) | 6.619 | 6.525 | 6.433 | 6.260 |

- **Data dominates:** going from 12.5% to 100% of the data lowers loss by about 0.3. Model size changes it by 0.1 at most.
- **Small-data runs stopped early.** At 12.5% and 25% of the data every run peaked at step 250, after hundreds of passes over the data.
- **Fitted Chinchilla constants:** E = 2.131, A = 1.002, α = 0.244, B = 6.504, β = 0.032.
  - The fitted β is tiny and E sits far below the observed losses, so the fit is degenerate.
  - The fit's `best_size` is 12 parameters; the D/20 rule gives 51,466.
  - **Fallback used:** the best N actually seen, 4,339,200.

![Scaling curves with our fit](../outputs_run1/3_scaling_laws/curves.png)

## 5. Steps 4 and 5: architecture and base model
- **Architecture:** width 256, 4 blocks, 4 heads (shape 64). N = 4,339,200 (12ℓd² + Vd = 4,194,304, plus positions and norms).
- **Base training:** AdamW, peak 3e-4, cosine schedule.
  - Best validation loss 6.2629 at step 1,250.
  - Early stopping ended the run at 2,750 steps (7 minutes).
- **Embedding check:** neighbouring bins get similar vectors, and they group by size of the return more than by sign. The model learned volatility, not direction.

![Base model losses](../outputs_run1/5_train_base/losses.png)

![What training did to the embeddings](../outputs_run1/5_train_base/embeddings.png)

## 6. Step 6: base model against the baselines
The base GPT forecasts tomorrow's distribution exactly from its next-token probabilities.

| Model | CRPS | Cov90 | Cov95 | QLIKE | Hit rate |
|---|---|---|---|---|---|
| garch | **0.8065** | 0.894 | 0.947 | **1.5966** | 0.529 |
| gpt_base | 0.8114 | 0.884 | 0.940 | 1.6053 | 0.511 |
| chronos_mini_public | 0.8157 | 0.898 | 0.943 | 1.6210 | 0.510 |
| chronos_tiny_public | 0.8188 | 0.911 | 0.951 | 1.6245 | 0.509 |
| rw | 0.8263 | 0.905 | 0.939 | 1.7896 | – |

The base GPT is already better than both public Chronos models, with 8–20M parameters pretrained on other data, and better than the random walk. It is worse than GARCH on CRPS (significant) but not on QLIKE (p = 0.19).

## 7. Step 7: SFT
Template: `[past days] <forecast> answer`. One pass over 1991–2010, peak 1e-4. Held-out set: every 5th day of 2011–15.

| Variant | Answer loss before | after | Forecast |
|---|---|---|---|
| answers only (tomorrow's bin) | 6.819 | 6.245 | yes |
| worked (`<vol k>`, then tomorrow) | 11.817 | 3.979 (see note) | **not produced** |

Note: the worked loss is averaged over the two answer tokens, so it is not comparable with the answers-only loss.
- Answers only: the after-loss of 6.245 is just under the base model's 6.263.
- Worked SFT: training finished, but the run was cut off before its forecast was saved, so step 8 has no worked model.

## 8. Step 8: final test results (2016-01-04 to 2026-09-30, 49 industries)
| Model | CRPS | Cov90 | Cov95 | QLIKE | Hit rate | Leftover clustering |
|---|---|---|---|---|---|---|
| garch | **0.8065** | 0.894 | 0.947 | **1.5966** | 0.529 | 29% |
| gpt_sft_answers | 0.8073 | 0.902 | 0.949 | 1.5988 | 0.527 | 67% |
| gpt_base | 0.8114 | 0.884 | 0.940 | 1.6053 | 0.511 | 51% |
| chronos_mini_public | 0.8157 | 0.898 | 0.943 | 1.6210 | 0.510 | 86% |
| chronos_tiny_public | 0.8188 | 0.911 | 0.951 | 1.6245 | 0.509 | 84% |
| rw | 0.8263 | 0.905 | 0.939 | 1.7896 | – | 100% |

Note: leftover clustering = share of industries where the Ljung–Box test still rejects on squared standardized errors. Lower is better.

**Diebold–Mariano tests** (pooled, Newey–West). Negative means the model is better than the comparison. "Industries better / worse" counts significant per-industry results.

| Model vs | Metric | DM | p | industries better / worse |
|---|---|---|---|---|
| gpt_sft_answers vs garch | CRPS | 1.06 | 0.29 | 2 / 1 |
| gpt_sft_answers vs garch | QLIKE | 0.28 | 0.78 | 0 / 1 |
| gpt_base vs garch | CRPS | 5.32 | < 0.001 | 0 / 26 |
| gpt_base vs garch | QLIKE | 1.30 | 0.19 | 0 / 5 |
| chronos_mini_public vs garch | CRPS | 4.73 | < 0.001 | 0 / 46 |
| chronos_tiny_public vs garch | CRPS | 5.82 | < 0.001 | 0 / 48 |
| gpt_sft_answers vs rw | CRPS | −6.34 | < 0.001 | 49 / 0 |
| garch vs rw | CRPS | −5.49 | < 0.001 | 49 / 0 |

![Predicted volatility vs realized absolute returns, 2016-2020](../outputs_run1/8_final/test_vol_vs_absret.png)

**Reading:**
- Our from-scratch GPT, after SFT, is statistically indistinguishable from GARCH on both distribution scores, and its intervals are slightly better calibrated.
- It leaves more volatility clustering unexplained than GARCH: 67% vs 29% of industries.
- Every model beats the random walk, so volatility is partly predictable. No hit rate is far from 0.5, so direction is not.

## 9. What changes in the current run, and why
| Run 1 issue | Change in the current run |
|---|---|
| V = 4096 won through the 0.01% rounding (§4) | U(−0.005, 0.005)% noise before tokenizing. Empty middle bins at V = 4096 drop from 29% to 0% |
| Small model's best peak at the grid edge (§3) | 1e-2 added to the sweep; a warning is printed if the pick is at an edge |
| Early stopping chose the step automatically, with no view of the train-validation gap | 12% gap rule: stop where validation is 12% above training, train 50% more steps for the plot, and mark the lowest-validation and selected points |
| Worked-SFT forecast lost on disconnect (§7) | Forecasts saved one by one and skipped when already done |
| Interrupted long steps restarted from zero | GARCH search saved per industry; training runs resume from checkpoints |
