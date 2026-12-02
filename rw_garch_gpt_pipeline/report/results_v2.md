# Run 2: Results So Far (P4v3 on Colab, then P4v4 locally)

Stock returns, a GPT against GARCH · current run (version 2) · updated after each notebook · last update: step 2, 2026-11-30

## 1. Status
| Step | Notebook | Status | Outputs |
|---|---|---|---|
| 1 | `1_data` | **Done, checked** | `outputs/1_data/` (from Colab) |
| 2 | `2_step_sizes` | **Done, checked**; peaks re-picked locally (1e-3, 3e-4) | `outputs/2_step_sizes/` (from Colab) |
| 3 | `3_scaling_laws` | next | – |
| 4 | `4_architecture` | pending | – |
| 5 | `5_train_base` | pending | – |
| 6 | `6_base_model` | pending | – |
| 7 | `7_sft_and_cot` | pending | – |
| 8 | `8_final` | pending | – |

## 2. Settings of this run
- **Data:** French 49 industries, daily, value-weighted. Train ≤ 2010 (the only data used to estimate or train anything), validation 2011–2015, test 2016+.
- **Tokenizer:** one token per day, return ÷ industry scale into V − 10 equal bins over ±15 scale units. Returns get U(−0.005, 0.005)% noise before tokenizing (dequantization, seed 0).
- **Training (steps 2, 3, 5):** AdamW (0.9, 0.95, wd 0.1), warmup 200, cosine schedule, batch 64, check every 250 steps.
  - **Stopping (gap rule):** stop at the first check where validation loss is 12% above training loss, then train 50% more steps for the plot.
  - **Kept checkpoint:** the lowest-validation one (changed after step 2, see §4). The 12% checkpoint is saved too.
- **Step-size grid:** {1e-4, 3e-4, 1e-3, 3e-3, 1e-2}, at sizes 64 × 1 and 256 × 4, up to 6,000 steps. Peak = lowest validation loss.
- **GARCH(p,q)-t:** p, q ∈ {1..7}, by BIC on ≤ 2010, fitted once.
- **Environment:** steps 1–2 on Colab (Tesla T4); step 3 onward on the local GPU.
  - Python 3.13.16, torch 2.14.1+cu130, numpy 2.4.6, pandas 2.2.3, arch 8.0.0.
  - chronos-forecasting 2.3.2, transformers 5.22.1.
  - Full list in `outputs/environment.txt`.

## 3. Step 1: data, tokenization, embeddings, baselines
**Splits**

| Split | First day | Last day | Days | Observed returns (tokens) |
|---|---|---|---|---|
| train | 1926-07-01 | 2010-12-31 | 22,379 | 1,029,321 |
| val | 2011-01-03 | 2015-12-31 | 1,258 | 61,642 |
| test | 2016-01-04 | 2026-09-30 | 2,701 | 132,349 |

**Volatility clustering (≤ 2010).** Mean autocorrelation across the 49 industries:

| Lag | r | \|r\| | r² |
|---|---|---|---|
| 1 | 0.038 | 0.317 | 0.252 |
| 5 | 0.006 | 0.266 | 0.174 |
| 10 | 0.012 | 0.230 | 0.129 |
| 20 | 0.010 | 0.208 | 0.100 |
| 50 | −0.006 | 0.175 | 0.076 |

- Ljung–Box on r² (lags 5, 10, 20) and the ARCH-LM test reject at 5% for **all 49** industries.
- Returns themselves show small but significant autocorrelation in 96–100% of industries, mostly at lag 1 (0.04).
- So volatility is strongly persistent while direction is close to unpredictable.

![Volatility clustering in the training data](../outputs/1_data/acf.png)

**GARCH(p,q)-t order by BIC (≤ 2010).** 2,401 fits (49 industries × 49 orders); 37 fits did not converge, all in 5 industries, and were excluded.

| q | 1 | 2 | 3 | 4 | 5 | 7 |
|---|---|---|---|---|---|---|
| industries | 3 | 14 | 16 | 7 | 1 | 8 |

p = 1 for every industry. Most industries need more than one lagged variance (q ≥ 2 for 46 of 49), so GARCH(1,1) would be too short for them.

**Tokenizer**

| Vocabulary V | Bins | Median width (%) | Outer bins share | Empty middle bins: raw → noise |
|---|---|---|---|---|
| 256 | 246 | 0.119 | 0.057% | 0% → 0% |
| 1024 | 1014 | 0.029 | 0.055% | 0% → 0% |
| 4096 | 4086 | 0.007 | 0.053% | median 29% (max 56%) → 0% |

- Returns are published rounded to 0.01%. At V = 4096, bins (0.007%) are narrower than that rounding, so without noise many bins can never be used.
- The noise fills them, so step 3 can compare vocabularies fairly.
- The last column counts empty bins in each industry's middle 90% of returns, without and with the noise. It was measured locally on the same data.
- Round trip check on 2010-12 returns: decoding a token gives the bin centre, within half a bin of the return (e.g. 0.84% → 0.837%).

**Embeddings + model (untrained check, V = 1024, 64 × 1).**
- Embedding table 1024 × 64, position table 512 × 64; looking up a token returns its row.
- Learned numbers 148,416, against 12ℓd² + Vd = 114,688. The rest is positions (32,768) plus small norms and biases.

**Baselines (test forecasts saved for step 8).**
- `forecasts/test/garch.parquet` and `rw.parquet`: 132,349 industry-days each.
- Scores come in step 6/8.

**Check against run 1.** Splits, tokenizer table, GARCH orders and BIC values, and both baseline forecasts are **identical** to run 1. This is expected, because none of the run 2 changes touch step 1's estimation. The dequantization only affects what the GPT sees from step 2 on.

## 4. Step 2: step sizes
Ten runs (V = 1024): 2 sizes × 5 peaks, each up to 6,000 steps, checked every 250 steps. Time on the T4: about 4 minutes per small run and 38–51 minutes per large run, about 3.6 h in total.

| N | Peak | Lowest validation | at step | 12% gap reached at | Validation there | Steps run |
|---|---|---|---|---|---|---|
| 148,416 (64 × 1) | 1e-4 | 5.1262 | 4,250 | never | – | 6,000 |
| 148,416 | 3e-4 | 5.1226 | 2,250 | never | – | 6,000 |
| 148,416 | **1e-3** | **5.1190** | 1,500 | never | – | 6,000 |
| 148,416 | 3e-3 | 5.1212 | 1,500 | never | – | 6,000 |
| 148,416 | 1e-2 | 5.1261 | 750 | never | – | 6,000 |
| 3,552,768 (256 × 4) | 1e-4 | 5.1108 | 750 | never | – | 6,000 |
| 3,552,768 | **3e-4** | **5.1094** | 1,500 | 4,750 | 5.3378 | 6,000 |
| 3,552,768 | 1e-3 | 5.1115 | 1,000 | 3,250 | 5.3317 | 5,000 |
| 3,552,768 | 3e-3 | 5.1168 | 750 | 3,000 | 5.3216 | 4,500 |
| 3,552,768 | 1e-2 | 5.1134 | 1,000 | 3,500 | 5.3365 | 5,250 |

**Chosen peaks: 1e-3 for 148K, 3e-4 for 3.55M.** Neither is at the edge of the grid. Run 1 picked 3e-3 and 3e-4.

**What the runs show.**
- **The small model barely overfits.** Its gap stays at 1–2.5% for all 6,000 steps, and validation is flat after about step 750.
- **The large model memorizes.** Validation reaches its lowest at steps 750–1,500, while the gap is still only about 1.5%. Training loss then keeps falling, validation rises, and the 12% gap comes 2,000–3,000 steps later.
- **By the 12% point, validation is about 0.22 nats worse than its lowest.** That is worse than the model after only 250 steps.
- **The peak matters little.** At each size, all five peaks are within 0.008 of each other on lowest validation.

![Large model, peak 3e-4: training stops 50% after the 12% gap; the lowest validation is far earlier](../outputs/2_step_sizes/w256_b4_peak0.0003/losses.png)

**Decision taken after step 2.**
- The 12% gap is measured relative to a loss of about 5 nats, so it equals about 0.6 nats. On this data the gap is only 1–3% while validation is flat.
- So keeping the 12% checkpoint would keep an overfit model. It also made the sweep pick 1e-4, the one large run that never reached 12%.
- **Change:** runs still stop at 12% plus 50% (for the plots), but the kept model is the **lowest-validation checkpoint** (`select: lowest_val`). Peaks are compared on lowest validation, and the lowest wins (`close: 0`).
- No step 2 run needed re-training. Notebook 2 was re-run in P4v4: it skipped all 10 runs and re-picked 1e-3 and 3e-4 (no edge warning).

## 5. Step 3: scaling laws
Pending.

## 6. Step 4: architecture
Pending.

## 7. Step 5: base model
Pending.

## 8. Step 6: base model against baselines
Pending.

## 9. Step 7: SFT
Pending.

## 10. Step 8: final results
Pending.
