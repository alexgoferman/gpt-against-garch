# P4v4: Stock Returns, a GPT against GARCH (class-code version, run locally)

P4v3 moved to a local Jupyter setup with a GPU. Steps 1–2 of run 2 (done on Colab) are copied into `outputs/`.

A small GPT trained from scratch on daily industry returns, built step by step from the class code in `neellm/`. The design is in `BLUEPRINT.md`.

## Run order (`notebooks/`)
| Notebook | Step | GPU? | Notes |
|---|---|---|---|
| `0_setup` | install + download public Chronos | – | once per environment |
| `1_data` | 1a data, 1b tokenization, 1c embeddings + model | no | GARCH BIC search 1–2 h, done once (or copy `garch_orders.csv` from P4v1/P4v2 into `outputs/1_data/`) |
| `1e_garch11_rolling` | the brief's GARCH(1,1)-t: refit monthly on a rolling 10-year window, test forecasts, scored against RW | no | ~2 min on 8 cores; needs `1_data` first |
| `1f_garch_pq_rolling` | GARCH(p,q)-t with each industry's ≤2010 BIC order, refit monthly on the same rolling window; test forecasts | no | a few min on 8 cores; needs `1_data` and `1e_garch11_rolling` first |
| `1g_garch_q_rolling` | GARCH(1,q)-t, q by BIC on each month's window; validation (2011–15) picks it or 1f as the GARCH(p,q) (`garch_pq` in `choices.json`); test forecasts | no | ~70k fits, ~10–30 min on 8 cores; needs `1e` and `1f` first |
| `2_step_sizes` | learning-rate sweep | yes | 8 short runs |
| `3_scaling_laws` | vocabulary, N × D grid, our Chinchilla fit | yes | 3 + 20 runs |
| `4_architecture` | width, blocks, heads for N | no | |
| `5_train_base` | base model with AdamW | yes | continues from `checkpoint.pt` if stopped |
| `6_base_model` | base model vs RW, GARCH, public Chronos | yes | |
| `4b_architectures` | three sizes from `architectures.sizes` (99K, 3.36M, 10.9M) | no | used instead of 4–6 in run 2 |
| `5b_train_bases` | one base model per size, `5b_train_base/base_<name>` | yes | finished runs are skipped |
| `6b_base_models` | all three as `gpt_base_<name>` vs RW, rolling GARCH(1,1), the picked GARCH(p,q), public Chronos | yes | Chronos computed once; needs `1g` first |
| `8_final` | all models, DM tests, σ vs \|r\| | no | |

- **Stopping rule:** each training run in steps 2, 3 and 5 stops where validation loss is 12% above training loss, then trains 50% more steps for its plot (`outputs/<step>/<run>/losses.png`). The kept model (`best.pt`) is the lowest-validation checkpoint. Settings are under `train:` in `config.yaml`.
- **Run 1** (before dequantization and the stopping rule) is kept in `outputs_run1/`.
- **Re-running a notebook skips runs that already finished** (each run folder has a `summary.json` or `log.json`).
- **Decisions are passed between notebooks** in `outputs/choices.json`.
- **Quick test on any machine:** set the environment variable `P4_CONFIG` to a smaller copy of `config.yaml` (fewer industries, a shorter context, fewer steps).

## Running locally
1. Install torch with CUDA for your GPU (https://pytorch.org/get-started/locally/), then run `0_setup` once (it installs `requirements.txt`).
2. Start Jupyter so that each notebook runs from `P4v4/notebooks` (the notebooks import `src/` from one folder up).
3. Open each notebook in order and run all cells, or run `run_all`.

## Layout
```
config.yaml           all settings, grouped by step
src/                  tokenizer, tiny_model, batches, step_sizes, scaling_laws, train_base, forecast,
                      public_chronos, evaluate, metrics, stats_tests, garch_*, random_walk, vol_clustering, data
notebooks/            0_setup … 6b, 8_final (no step 7: fine-tuning was dropped)
outputs/              one folder per step + forecasts/ + choices.json
```
