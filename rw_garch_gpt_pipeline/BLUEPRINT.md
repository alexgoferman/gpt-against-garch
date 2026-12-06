# P4v4 Blueprint (same design as P4v3, run locally): Stock Returns, a GPT against GARCH (built from the class code)

Every part is taken from the class folder `neellm/` and rewritten for daily returns. P4v1 and P4v2 stay as they were.

**Fixed:** French 49 industries, daily, value-weighted. Train ≤ 2010 (the only data used to learn anything), validation 2011–2015, test 2016+. GARCH(p,q)-t, (p,q) ∈ {1..7}², by BIC on ≤ 2010. Model trained from scratch.

## Flow, and where each piece comes from
| Step | Notebook | Class reference | Our version | Module |
|---|---|---|---|---|
| 1a Data | `1_data` | (P4v2 step 1) | Splits, token counts, volatility clustering, RW and GARCH baselines | `data`, `garch_*`, `random_walk`, `vol_clustering` |
| 1b Tokenization | `1_data` | `01_bpe_tokenization/bpe.py` | One token per day: return ÷ industry scale (≤2010 mean \|r\|) → one of V−10 equal bins. Specials: `<missing>`, `<forecast>`, `<vol0..7>`. No BPE merges, so that next token = next day. | `tokenizer.py` |
| 1c Embeddings + model | `1_data` | `02_embeddings`, `03_transformers/tiny_model.py` | `token_table` + `position_table` → Blocks (`nn.MultiheadAttention`, causal mask) → output sharing the token table | `tiny_model.py` |
| 1d GARCH(1,1) | `1d_garch11` | (added) | Second GARCH benchmark: order (1,1) for every industry, same fit-once-on-≤2010 / filter-forward model as GARCH(p,q). Compared with every model (6b, 8_final, also as a Diebold–Mariano reference) and head-to-head with GARCH(p,q) on validation and test | `garch_model.fit_fixed`, `evaluate` |
| 1e Rolling GARCH(1,1) | `1e_garch11_rolling` | (added, the brief's benchmark) | GARCH(1,1)-t refit each test month on the 2,520 returns before it (`garch.rolling.window`), sigma filtered daily with fixed params; test-period fits slide into 2011+ but only see past days. Main Diebold–Mariano reference; scores every model | `garch_rolling`, `evaluate` |
| 1f Rolling GARCH(p,q) | `1f_garch_pq_rolling` | (added) | Same monthly refit as 1e, but each industry keeps its BIC order from `1_data` (≤2010): do extra lags help once parameters are refit? | `garch_rolling.forecast(..., orders)`, `evaluate` |
| 2 Step sizes | `2_step_sizes` | `step_sizes.ipynb`, notes Part 1 | `cosine` / `wsd`; sweep peaks {1e-4, 3e-4, 1e-3, 3e-3} with short runs at two sizes; lowest validation loss, the smaller peak if close | `step_sizes.py` |
| 3 Scaling laws | `3_scaling_laws` | `scaling_laws.ipynb`, notes Part 2 | (a) V ∈ {256, 1024, 4096} by continuous NLL; (b) grid of 5 sizes × 4 data amounts; (c) **our own** E, A, α, B, β, then `size_error`, `text_error`, `loss`, `size_needed`, `best_size`, D/20 | `scaling_laws.py` |
| 4 Architecture | `4_architecture` | `scaling_laws.ipynb` (`count`, `choose_architecture`) | N ≈ 12ℓd² + Vd, shape 64, heads d/64. If the fitted best size is far outside the trained sizes, use the best N actually seen | `scaling_laws.py` |
| 5 Train with Adam | `5_train_base` | `03_transformers/train_gpu.py` | AdamW (0.9, 0.95, wd 0.1), warmup + cosine to peak/10, clipping, bf16, checkpoint/continue, `losses.csv`, `samples.txt` (20-day paths), early stopping. Checks: sampled paths; embeddings of neighbouring bins | `batches.py`, `train_base.py` |
| 6 Base model | `6_base_model` | `1_base_to_chat` §1 (base continues text) | Base GPT as a 1-day forecaster (exact quantiles from next-token probabilities) vs RW, GARCH, public Chronos tiny/mini (pretrained by others) | `forecast.py`, `public_chronos.py`, `evaluate.py` |
| 4b–6b Three base models | `4b_architectures`, `5b_train_bases`, `6b_base_models` | as 4–6 | Run 2: the fit's size (99K) and the two tied best sizes (3.36M, 10.9M), each trained, forecast and scored as `gpt_base_<name>`. Sizes in `architectures.sizes` | same modules |
| 7 SFT + CoT | `7_sft_and_cot` | `1_base_to_chat` §5–6, `2_sft_and_cot` | Template `[past days] <forecast> answer`; labels IGNORE except the answer. **Answers only:** tomorrow's token. **Worked:** `<vol k>` (next-5-day volatility level), then tomorrow. Small peak, one pass, 1991–2010. The worked forecast mixes over the 8 levels | `sft.py`, `forecast.py` |
| 7c GRPO | (later) | `3_grpo` | Planned: a 90% interval for tomorrow (LOW, HIGH tokens), reward = −interval score, 8 samples per context, group-normalized advantage | — |
| 8 Final | `8_final` | — | All models: CRPS, Cov90/95, QLIKE, hit rate, leftover clustering, DM tests, σ vs \|r\| plot | `evaluate.py` |

## Choices passed between steps
Each step writes to `outputs/choices.json`: `peaks` (2), `vocab_size` and `scaling` (3), `architecture` (4), `base` (5), `sft` (7). Later notebooks read them. Edit the file to override a choice.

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
- **SFT peak 1e-4:** about 10× below pretraining (the class used 100× for a 0.5B pretrained model; ours is tiny and from scratch).
