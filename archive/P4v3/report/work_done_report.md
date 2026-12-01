# Project 4: Work Done and Work Remaining

Stock returns, a GPT against GARCH · status report · 2026-11-29

## 1. Summary
- **Goal (PDF Project 4):** can a Chronos-style language model trained on daily returns produce 1-day forecast distributions as good as GARCH? The expectation: direction is unpredictable, volatility partly predictable.
- **Current version, P4v3:** a small GPT trained from scratch, built step by step from the class code (`neellm/`) in the course order: data, tokenization, embeddings, step sizes, scaling laws, architecture, training with Adam, base model, SFT, final.
- **Status:** all 8 steps ran end to end on Colab on the full data. Every output is saved in `P4v3/outputs/`.
- **Headline result:** after SFT (answers only), our GPT **ties GARCH** on CRPS (0.8073 vs 0.8065, DM p = 0.29) and QLIKE (1.5988 vs 1.5966, p = 0.78), with almost exact interval coverage (90.2% / 94.9%). It beats both public Chronos models and the random walk on every score. Direction is not predictable (hit rates 0.51–0.53).
- **Open problems:** the vocabulary (V = 4096) was chosen through a data-rounding artifact. The worked-SFT forecast is missing. The Chinchilla fit is degenerate because the data is the limit. Details in §8, plan in §10.

## 2. Guideline checklist (PDF Project 4)
| Requirement | Status | Where |
|---|---|---|
| Split by time: train ≤ 2010, validate 2011–2015, test 2016+ | Done | `config.yaml`; checked in step 1 |
| GARCH with Student-t errors per series | Done, as GARCH(p,q) with (p,q) chosen by BIC (per your instruction) | `src/garch_order.py`, `src/garch_model.py` |
| Refit GARCH monthly on a rolling window | **Changed:** parameters fit once on ≤2010 (no post-2010 data in estimation, per your instruction) | to be stated in the report |
| (a) Public Chronos with no training | Done: chronos-t5-tiny and -mini, zero-shot | `src/public_chronos.py`, step 6 |
| (b) Chronos trained on returns | Done as our own GPT trained from scratch, plus SFT | steps 5, 7 |
| Random walk floor (zero mean, historical volatility) | Done: σ from the trailing 252 days | `src/random_walk.py` |
| Test-period table: CRPS, 90%/95% coverage, QLIKE | Done (plus hit rate and leftover clustering) | `outputs/8_final/test_scores.csv` |
| Test whether differences are real | Done: Diebold–Mariano with Newey–West errors, pooled and per industry | `outputs/8_final/test_dm_tests.csv` |
| Plot of predicted volatility vs realized \|r\| through 2020 | Done | `outputs/8_final/test_vol_vs_absret.png` |
| A clear answer: where it matches GARCH, where it loses, why direction can't be predicted | Draft in §6.8 | report text still to write |
| Deliverables: code + README with pinned versions, report ≤ 6 pages, 20-minute presentation | Code and README done; versions need to be re-pinned for Colab; report and presentation **not started** | §10 |

## 3. Version history
| Version | What it was | Outcome |
|---|---|---|
| **P4v1** | Chronos-T5 (tiny 8.4M, mini 20M) trained from scratch with the Chronos tokenizer; 16-day training targets; GARCH(p,q)-t; first full evaluation | Tiny-scratch beat GARCH: CRPS 0.8037 vs 0.8065, QLIKE 1.5751 vs 1.5966, both significant. Exact quantiles removed about 0.008 of CRPS noise that came from sampling |
| **P4v2** | Restructured to the course flow (step sizes, scaling laws) with a GPT and fixed per-industry scaling | Built and tested on CPU; superseded by P4v3 before full runs |
| **P4v3** (current) | The same flow rebuilt from the class code (`bpe.py`, `tiny_model.py`, `train_gpu.py`, `step_sizes.ipynb`, `scaling_laws.ipynb`, `1_base_to_chat`, `2_sft_and_cot`), with notebooks per step | All 8 steps run on Colab; results in §6 |

P4v1 and P4v2 are kept unchanged as references.

## 4. P4v3 design
**Fixed constraints:**
- French 49 Industry Portfolios, daily, value-weighted, 1926-07-01 to 2026-09-30.
- Nothing after 2010 is used to estimate anything: tokenizer scales, GARCH parameters and model weights.
- Our model is trained from scratch.
- Modular code, brief comments.

| Step | Notebook | Class reference | What we built | Module |
|---|---|---|---|---|
| 1a Data | `1_data` | (P4v2) | Splits, token counts, volatility clustering, RW and GARCH baselines | `data`, `garch_*`, `random_walk`, `vol_clustering` |
| 1b Tokenization | `1_data` | `bpe.py` | One token per day: return ÷ industry scale (≤2010 mean \|r\|) → one of V−10 equal bins over ±15 scale units. Specials: `<missing>`, `<forecast>`, `<vol0..7>`. No BPE merges, so that next token = next day | `tokenizer.py` |
| 1c Embeddings + model | `1_data` | `02_embeddings`, `tiny_model.py` | `token_table` + `position_table` → Blocks → output sharing the token table | `tiny_model.py` |
| 2 Step sizes | `2_step_sizes` | `step_sizes.ipynb` | `cosine` / `wsd`; sweep peaks {1e-4, 3e-4, 1e-3, 3e-3} at two sizes, 2,000 steps each | `step_sizes.py` |
| 3 Scaling laws | `3_scaling_laws` | `scaling_laws.ipynb` | Vocabulary comparison; 5 sizes × 4 data amounts; our own Chinchilla constants; `size_needed`, `best_size`, D/20 | `scaling_laws.py` |
| 4 Architecture | `4_architecture` | `count`, `choose_architecture` | N ≈ 12ℓd² + Vd, shape 64, heads d/64; falls back to the best N seen if the fit is unusable | `scaling_laws.py` |
| 5 Train with Adam | `5_train_base` | `train_gpu.py` | AdamW (0.9, 0.95, wd 0.1), warmup + cosine to peak/10, clipping 1.0, bf16, checkpoint/continue, early stopping; sampled paths; embedding check | `batches.py`, `train_base.py` |
| 6 Base model | `6_base_model` | `1_base_to_chat` §1 | Rolling 1-day forecasts with exact quantiles; vs RW, GARCH, public Chronos | `forecast.py`, `public_chronos.py`, `evaluate.py` |
| 7 SFT + chain of thought | `7_sft_and_cot` | `1_base_to_chat` §5–6, `2_sft_and_cot` | Template `[past days] <forecast> answer`, labels −100 except the answer. Answers only vs worked (`<vol k>` first). 1991–2010, peak 1e-4, one pass | `sft.py` |
| 8 Final | `8_final` | — | All models: scores, DM tests, volatility plot | `evaluate.py` |

**Supporting pieces:**
- `run_all.ipynb` runs every step in one Colab runtime.
- `outputs/choices.json` passes each step's decision to the later steps.
- Re-running a notebook skips work that has finished.

**Departures from the class code:**
- No BPE merges.
- The output layer shares the token table, matching the notes' N formula.
- Scaling constants are fitted on our runs.
- Width can go below 64 in the grid.
- `choose_architecture` compares sizes on a log scale.
- The SFT peak is 1e-4.
- Dropout 0.1 is used inside attention and at the end of the feed-forward network; the class model has no dropout.

## 5. The model that was trained
| Setting | Value (from `choices.json`) |
|---|---|
| Type | Decoder-only GPT, causal, pre-LayerNorm |
| Vocabulary V | 4096 (10 special + 4086 bins), but see problem 8.1 |
| Width d / blocks ℓ / heads h | 256 / 4 / 4 |
| Context | 512 trading days |
| Learned numbers | 4,339,200 (count 12ℓd² + Vd = 4,194,304, plus positions and norms) |
| Peak learning rate | 3e-4 (step 2's choice for this size) |

## 6. Results by step
### 6.1 Data, tokenization, baselines (step 1)
| Split | Days | Tokens (observed returns) |
|---|---|---|
| Train 1926-07-01 → 2010-12-31 | 22,379 | 1,029,321 |
| Validation 2011-01-03 → 2015-12-31 | 1,258 | 61,642 |
| Test 2016-01-04 → 2026-09-30 | 2,701 | 132,349 |

| Lag | ACF of r | ACF of \|r\| | ACF of r² |
|---|---|---|---|
| 1 | 0.038 | 0.317 | 0.252 |
| 10 | 0.012 | 0.230 | 0.129 |
| 50 | −0.006 | 0.175 | 0.076 |

- ARCH-LM and Ljung-Box on r² reject "no clustering" in 100% of industries. Ljung-Box on r rejects in 96–100%, but only because of the huge sample; 0.04 is economically negligible.
- **GARCH orders by BIC (49 industries):** p = 1 everywhere; q = 1: 3, q = 2: 14, q = 3: 16, q = 4: 7, q = 5: 1, q = 7: 8 (at the edge of the grid).
- **Tokenizer:** the median bin width is 0.119% (V = 256), 0.029% (1024) and 0.007% (4096). The share of values falling in the two open-ended outer bins is about 0.05% for every V.

![Volatility clustering in the training data](../outputs_run1/1_data/acf.png)

### 6.2 Step sizes (step 2)
| Model | Peak 1e-4 | 3e-4 | 1e-3 | 3e-3 | Chosen |
|---|---|---|---|---|---|
| 148K (width 64, 1 block) | 5.1382 | 5.1245 | 5.1204 | **5.1181** | 3e-3 |
| 3.55M (width 256, 4 blocks) | 5.1101 | **5.1036** | 5.1061 | 5.1127 | 3e-4 |

- The larger model wants the smaller step, as the notes say.
- The small model's best rate sits at the **edge** of the grid, so its true optimum may be higher; the sweep should be extended to 1e-2.
- All differences are small (≤ 0.02 nats).
- The sweep ran at V = 1024. Rates for other sizes are interpolated in log N.

![Learning-rate sweep](../outputs_run1/2_step_sizes/sweep.png)

### 6.3 Scaling laws (step 3)
**Vocabulary** (width 128, 2 blocks; continuous NLL in nats per return): V = 256: 1.556 · V = 1024: 1.566 · **V = 4096: 1.334, chosen**. Problem 8.1 explains why this comparison is not valid.

**Grid (V = 4096), best validation loss:**

| Data D (tokens) | 160K params | 345K | 987K | 4.34M | 12.4M | Passes over data |
|---|---|---|---|---|---|---|
| 112,928 (1/8) | 6.612 | 6.625 | 6.654 | 6.600 | 6.619 | ~508 |
| 247,202 (1/4) | 6.553 | 6.558 | 6.539 | 6.526 | 6.525 | ~232 |
| 493,111 (1/2) | 6.494 | 6.493 | 6.448 | 6.438 | 6.433 | 133–150 |
| 1,029,321 (all) | 6.344 | 6.350 | 6.282 | **6.260** | 6.260 | 80–239 |

- **Loss depends strongly on data, weakly on model size.** 9× more data lowers the loss by about 0.35; 77× more parameters by at most 0.08.
- **Every run overfits early.** With 1/8 to 1/4 of the data, the best checkpoint is at step 250.
- **Our fitted constants:** E = 2.131, A = 1.002, α = 0.244, B = 6.504, β = 0.032. The resulting `best_size` is **12 parameters** (degenerate), while D/20 = 51,466.
- Step 4 therefore used the best N seen, 4,339,200.

![Scaling curves with our fit](../outputs_run1/3_scaling_laws/curves.png)

### 6.4 Architecture (step 4)
- The fallback was used: the target N is 4,339,200, i.e. width 256, 4 blocks, 4 heads, V = 4096.
- The token table (4096 × 256 ≈ 1.05M) is about a quarter of the model.

### 6.5 Base model training (step 5)
| Step | Training loss | Validation loss |
|---|---|---|
| 250 | 6.952 | 6.500 |
| 1,000 | 6.158 | 6.265 |
| **1,250 (best, kept)** | 6.110 | **6.263** |
| 2,000 | 5.963 | 6.347 |
| 2,750 (early stop) | 5.702 | 6.595 |

- **Clear overfitting after step 1,250:** training loss keeps falling while validation loss rises. Early stopping kept step 1,250, about 41M tokens, roughly 40 passes over the data.
- **Embedding check:** the bin rows are grouped by **size, not sign**. Large positive and large negative returns get similar embeddings, and returns near zero form their own group. This is volatility clustering, learned inside the token table.
- **The neighbouring-bin similarity has a sawtooth pattern** (distance 1 ≈ 0.50, distance 2 ≈ 0.58). That fits the rounding artifact in problem 8.1, where alternate bins are rarely used.

![Base model losses](../outputs_run1/5_train_base/losses.png)

![What training did to the embeddings](../outputs_run1/5_train_base/embeddings.png)

### 6.6 Base model as a forecaster (step 6) and SFT (step 7)
- **SFT, answers only:** held-out loss 6.819 (base model, before SFT) → 6.293 after 250 steps → **6.245** at the end. That's 3,857 steps, one pass over 1991–2010.
- **SFT, worked solution:** held-out loss 11.82 → **3.98** (it includes the `<vol k>` token, so it isn't comparable with answers-only). Its test forecast was **not produced** (problem 8.4).

### 6.7 Final comparison (step 8, test period, 132,349 forecasts)
| Model | CRPS ↓ | Cov90 | Cov95 | QLIKE ↓ | HitRate | Leftover clustering |
|---|---|---|---|---|---|---|
| GARCH(p,q)-t | **0.8065** | 0.894 | 0.947 | **1.5966** | 0.530 | **29%** |
| **GPT + SFT (answers)** | 0.8073 | **0.902** | **0.949** | 1.5988 | 0.527 | 67% |
| GPT base | 0.8114 | 0.884 | 0.940 | 1.6053 | 0.511 | 51% |
| Chronos mini, public | 0.8157 | 0.898 | 0.943 | 1.6210 | 0.510 | 86% |
| Chronos tiny, public | 0.8188 | 0.911 | 0.951 | 1.6245 | 0.509 | 84% |
| Random walk | 0.8263 | 0.905 | 0.939 | 1.7896 | – | 100% |

| Model vs GARCH | CRPS: DM stat (p) | QLIKE: DM stat (p) | Industries better / worse (CRPS) |
|---|---|---|---|
| GPT + SFT (answers) | 1.06 (0.29), tie | 0.28 (0.78), tie | 4% / 2% |
| GPT base | 5.32 (< 0.001), worse | 1.30 (0.19), tie | 0% / 53% |
| Chronos mini, public | 4.73 (< 0.001), worse | 2.04 (0.04), worse | 0% / 94% |

Every model beats the random walk significantly on CRPS and QLIKE: GPT + SFT has DM −6.34 on CRPS and −3.00 on QLIKE.

![Predicted volatility vs realized absolute returns, 2016-2020](../outputs_run1/8_final/test_vol_vs_absret.png)

### 6.8 Draft answer to the guideline question
1. **Where the GPT matches GARCH:** after SFT it is level with GARCH on the full distribution (CRPS) and on volatility (QLIKE), and its 90% and 95% intervals are better calibrated.
2. **Where it loses:** the base model, without SFT, is worse on CRPS and its intervals are too narrow. More industries keep some residual clustering than with GARCH (51–67% vs 29%), so GARCH captures day-to-day persistence more completely. P4v1's Chronos-T5 beat GARCH, so the current GPT setup has room to improve (§8, §10).
3. **Training on returns matters:** both public Chronos models, never trained on returns, lose to GARCH and miss most of the clustering.
4. **Direction:** every hit rate is ≤ 0.53. GARCH's 0.53 is only the share of up days, since its mean is constant. The autocorrelation of r is about 0, while |r| stays strongly persistent: size can be forecast, sign cannot. The embeddings reflect the same thing, grouping returns by size rather than sign.

## 7. Engineering fixes made during the runs
| Issue | Cause | Fix |
|---|---|---|
| Colab allocation took about 20 minutes per notebook | One runtime per notebook | `run_all.ipynb` runs all steps in one runtime |
| Out of memory in step 6 (1) | Scores computed for all 512 positions × V | `TinyModel.forward(ids, last=k)`: forecasting scores only the last position; SFT only the last 2 |
| Out of memory in step 6 (2) | A forecast batch of 512 → attention matrices of 0.5–3 GB per block | `forecast.batch: 64` |
| Variables from earlier steps filled the GPU in `run_all` | `%run` keeps variables | `free_memory()` after each step |
| Re-running step 5 would resume training past the early stop | No "finished" check | `done(run) or train(...)` |
| The fitted best N can be degenerate | Few points / data-limited fit | Step 4 falls back to the best N seen |
| Repeated identical error messages | The old files were still on Drive | Check cell (`ls` / `grep`) to confirm uploads |

## 8. Problems found in the review
**8.1 The vocabulary choice is biased by data rounding (most important).**
- All training returns lie on a 0.01% grid (the file has two decimals).
- With V = 4096 a bin is about 0.007% wide. Within ±1 typical move each industry has 272 bins but only about 195 distinct return values, so a median of 28% of bins (up to 56%) are never used.
- The model learns to put probability only on the usable bins. That lowers the continuous NLL artificially (1.33 vs about 1.56 for 256/1024); it isn't better forecasting.
- Steps 3–8 are built on V = 4096.

**8.2 The Chinchilla fit is degenerate.**
- The runs read the data 80–500 times and stop within 250–1,500 steps.
- The formula assumes fresh data (Muennighoff's caveat), so its best size of 12 parameters is meaningless.
- This is a reportable finding, not a bug: our data is the limit.

**8.3 Overfitting.** The base model and every grid run overfit early. Ways to push back: more dropout or weight decay, smaller models, or more data.

**8.4 The worked-SFT forecast is missing.** The model trained (`7_sft_and_cot/worked/best.pt`), but `forecasts/test/gpt_sft_worked.parquet` and `7_sft_and_cot/test_scores.csv` were not written, probably because Colab disconnected during notebook 7.

**8.5 Minor issues:**
- The base summary shows `val_nll` = NaN after a resumed run (the best NLL isn't stored in the checkpoint).
- The small-model learning-rate sweep isn't bracketed at the top.

## 9. Compute used (Colab GPU, from the run summaries)
| Step | GPU time |
|---|---|
| 2 Step sizes (8 runs) | about 68 min |
| 3 Vocabulary (3 runs) | about 22 min |
| 3 Grid (20 runs) | about 5.0 h |
| 5 Base model | 1,250 useful steps; early stop at 2,750 |
| 6–7 Forecasts and SFT | minutes each, after the memory fixes |

Outputs on disk: about 2.1 GB, mostly scaling-run checkpoints (1.2 GB) and forecasts (0.6 GB).

## 10. Remaining work
**A. Fixes, before the results are final**
1. **Vocabulary choice (8.1):** choose V by validation CRPS of 1-day forecasts, or dequantize (add uniform noise within the 0.01% rounding before tokenizing). Then re-run steps 3–8. Steps 1–2 stay valid.
2. **Worked-SFT forecast (8.4):** re-run notebook 7. Training is skipped; it only forecasts and scores.
3. **Step-size sweep:** add 1e-2 for the small model so its minimum is bracketed.
4. **Minor:** store the best NLL in the checkpoint; re-pin package versions for Colab (Python 3.12) in `requirements.txt`.

**B. Planned extensions** (one at a time, after A)
1. **Generic CSV loader:** test the trained model on any dataset (e.g. individual stocks) without retraining.
2. **GRPO (step 7c):** a 90% interval for tomorrow; reward = −interval score; 8 samples per context; group-normalized advantage (class `3_grpo`).
3. **Fight overfitting:** dropout or weight-decay settings, warmup–stable–decay, smaller V.
4. **Ablations to explain the P4v1 → P4v3 gap:** per-window scaling (Chronos) vs fixed per-industry scaling; T5 vs GPT; all-position vs answer-only loss.
5. **Robustness:** sub-periods (calm years vs 2020); coverage tests (Kupiec / Christoffersen); a GARCH(1,1) baseline and monthly refits as a robustness check.

**C. Deliverables (PDF)**
1. A report of at most 6 pages answering the 9 questions:
   - data
   - processing
   - tokenization
   - model
   - algorithm
   - step size
   - steps / tokens / hardware / hours
   - output
   - improvement
2. A 20-minute presentation with a live demo (e.g. forecasting one industry live, plus the σ vs |r| plot).
3. The code repository: README, pinned versions, the main result reproducible with `run_all.ipynb`.

## 11. Files
| Path | Content |
|---|---|
| `P4v3/BLUEPRINT.md`, `README.md`, `config.yaml` | Design, how to run, all settings |
| `P4v3/src/` | tokenizer, tiny_model, batches, step_sizes, scaling_laws, train_base, sft, forecast, public_chronos, evaluate, metrics, stats_tests, garch_*, random_walk, vol_clustering, data, setup |
| `P4v3/notebooks/` | `0_setup` … `8_final`, `run_all` |
| `P4v3/outputs/` | One folder per step, `forecasts/test/*.parquet`, `choices.json` |
| `P4v3/report/` | This report (`work_done_report.md` / `.pdf`) and `build_pdf.py` |
