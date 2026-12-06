# P4v4 Blueprint (same design as P4v3, run locally): Stock Returns, a GPT against GARCH (built from the class code)

Every part is taken from the class folder `neellm/` and rewritten for daily returns. P4v1 and P4v2 stay as they were.

**Fixed:** French 49 industries, daily, value-weighted. Train ≤ 2010 (the only data used to learn anything), validation 2011–2015, test 2016+. GARCH-t refit monthly on a rolling 10-year window (GARCH only may use post-2010 past days): (1,1) is the benchmark; the GARCH(p,q) is picked on validation between ≤2010 BIC orders and a monthly q search (p = 1). Model trained from scratch.

## Flow, and where each piece comes from
| Step | Notebook | Class reference | Our version | Module |
|---|---|---|---|---|
| 1a Data | `1_data` | (P4v2 step 1) | Splits, token counts, volatility clustering, RW, GARCH(p,q) order search on ≤2010 | `data`, `garch_order`, `random_walk`, `vol_clustering` |
| 1b Tokenization | `1_data` | `01_bpe_tokenization/bpe.py` | One token per day: return ÷ industry scale (≤2010 mean \|r\|) → one of V−10 equal bins. Specials: `<missing>`, `<forecast>`, `<vol0..7>`. No BPE merges, so that next token = next day. | `tokenizer.py` |
| 1c Embeddings + model | `1_data` | `02_embeddings`, `03_transformers/tiny_model.py` | `token_table` + `position_table` → Blocks (`nn.MultiheadAttention`, causal mask) → output sharing the token table | `tiny_model.py` |
| 1e Rolling GARCH(1,1) | `1e_garch11_rolling` | (added, the brief's benchmark) | GARCH(1,1)-t refit each test month on the 2,520 returns before it (`garch.rolling.window`), sigma filtered daily with fixed params; test-period fits slide into 2011+ but only see past days. Main Diebold–Mariano reference in 6b and 8_final | `garch_rolling`, `evaluate` |
| 1f Rolling GARCH(p,q) | `1f_garch_pq_rolling` | (added) | Same monthly refit as 1e, but each industry keeps its BIC order from `1_data` (≤2010) | `garch_rolling.forecast(..., orders)`, `evaluate` |
| 1g Rolling GARCH(1,q) | `1g_garch_q_rolling` | (added) | Each month GARCH(1,1)…(1,7)-t on the same window, lowest BIC kept (`garch.rolling.search`). Validation 2011–15 scores 1e, 1f and this; the lower QLIKE of 1f and 1g becomes `garch_pq` in `choices.json`, used in 6b and 8_final | `garch_rolling.forecast(..., "search")`, `evaluate` |
| 2 Step sizes | `2_step_sizes` | `step_sizes.ipynb`, notes Part 1 | `cosine` / `wsd`; sweep peaks {1e-4, 3e-4, 1e-3, 3e-3} with short runs at two sizes; lowest validation loss, the smaller peak if close | `step_sizes.py` |
| 3 Scaling laws | `3_scaling_laws` | `scaling_laws.ipynb`, notes Part 2 | (a) V ∈ {256, 1024, 4096} by continuous NLL; (b) grid of 5 sizes × 4 data amounts; (c) **our own** E, A, α, B, β, then `size_error`, `text_error`, `loss`, `size_needed`, `best_size`, D/20 | `scaling_laws.py` |
| 4 Architecture | `4_architecture` | `scaling_laws.ipynb` (`count`, `choose_architecture`) | N ≈ 12ℓd² + Vd, shape 64, heads d/64. If the fitted best size is far outside the trained sizes, use the best N actually seen | `scaling_laws.py` |
| 5 Train with Adam | `5_train_base` | `03_transformers/train_gpu.py` | AdamW (0.9, 0.95, wd 0.1), warmup + cosine to peak/10, clipping, bf16, checkpoint/continue, `losses.csv`, `samples.txt` (20-day paths), early stopping. Checks: sampled paths; embeddings of neighbouring bins | `batches.py`, `train_base.py` |
| 6 Base model | `6_base_model` | `1_base_to_chat` §1 (base continues text) | Base GPT as a 1-day forecaster (exact quantiles from next-token probabilities) vs RW, rolling GARCH(1,1), the picked GARCH(p,q), public Chronos tiny/mini (pretrained by others) | `forecast.py`, `public_chronos.py`, `evaluate.py` |
| 4b–6b Three base models | `4b_architectures`, `5b_train_bases`, `6b_base_models` | as 4–6 | Run 2: the fit's size (99K) and the two tied best sizes (3.36M, 10.9M), each trained, forecast and scored as `gpt_base_<name>`. Sizes in `architectures.sizes` | same modules |
| 8 Final | `8_final` | — | All models (step 7, fine-tuning, was dropped: not required by the brief): CRPS, Cov90/95, QLIKE, hit rate, leftover clustering, DM tests, σ vs \|r\| plot | `evaluate.py` |

## Choices passed between steps
Each step writes to `outputs/choices.json`: `garch_pq` (1g), `peaks` (2), `vocab_size` and `scaling` (3), `architecture` (4), `base` (5). Later notebooks read them. Edit the file to override a choice.

## Changes after run 1 (2026-11-29)
- **Dequantization:** returns are rounded to 0.01%. Before tokenizing, each return gets U(−0.005, 0.005)% noise (`tokenizer.dequantize`). Without it, bins narrower than the rounding stay empty and the vocabulary comparison favoured V = 4096 unfairly. Scales, volatility levels and scoring use the published returns.
- **Stopping rule (steps 2, 3, 5):** a run's stopping point is the first check where validation loss is 12% above training loss (`train.gap`, relative to `gap_reference`): validation flat, training still falling. Training then continues 50% more steps (`train.extra`) so the plot shows the choice. `best.pt` = the lowest-validation checkpoint (`select: lowest_val`, changed after run 2 step 2: on this data the 12% point comes well after the validation minimum, e.g. 5.338 vs 5.109); `gap.pt` is kept too. If the gap is never reached, the run goes to its step cap and keeps the lowest-validation checkpoint. Each run saves `losses.png`.
- **Step 2 sweep** adds 1e-2 and warns when the best peak is at the edge of the grid. Peaks are compared on each run's lowest validation loss, lowest wins (`close: 0`).
- **Robustness:** forecasts in steps 6–7 are saved one by one and skipped if newer than their checkpoint. The best NLL is stored in the checkpoint. Versions are recorded in `outputs/environment.txt`.
- **Run 1** results are kept in `outputs_run1/`.

## Departures from the class code (and why)
- **No BPE merges:** a token must be exactly one day.
- **Output layer shares the token table:** matches the notes' count N ≈ 12ℓd² + Vd. The class TinyStories model keeps a second table.
- **Scaling-law constants are fitted on our runs:** the notes say web-text constants don't carry over.
- **Width can go below 64 in the grid:** with ~1M training tokens, D/20 ≈ 50K learned numbers.
- **`choose_architecture` compares sizes on a log scale,** which suits small N.
