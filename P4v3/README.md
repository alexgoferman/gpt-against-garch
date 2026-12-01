# P4v3: Stock Returns, a GPT against GARCH (class-code version)

A small GPT trained from scratch on daily industry returns, built step by step from the class code in `neellm/`. The design is in `BLUEPRINT.md`.

## Run order (`notebooks/`)
| Notebook | Step | GPU? | Notes |
|---|---|---|---|
| `0_setup` | install + download public Chronos | – | once per Colab session |
| `1_data` | 1a data, 1b tokenization, 1c embeddings + model | no | GARCH BIC search 1–2 h, done once (or copy `garch_orders.csv` from P4v1/P4v2 into `outputs/1_data/`) |
| `2_step_sizes` | learning-rate sweep | yes | 8 short runs |
| `3_scaling_laws` | vocabulary, N × D grid, our Chinchilla fit | yes | 3 + 20 runs |
| `4_architecture` | width, blocks, heads for N | no | |
| `5_train_base` | base model with AdamW | yes | continues from `checkpoint.pt` if stopped |
| `6_base_model` | base model vs RW, GARCH, public Chronos | yes | |
| `7_sft_and_cot` | SFT: answers only vs worked (volatility level first) | yes | |
| `8_final` | all models, DM tests, σ vs \|r\| | no | |

- **Stopping rule:** each training run in steps 2, 3 and 5 stops where validation loss is 12% above training loss, then trains 50% more steps for its plot (`outputs/<step>/<run>/losses.png`). The kept model (`best.pt`) is the lowest-validation checkpoint. Settings are under `train:` in `config.yaml`.
- **Run 1** (before dequantization and the stopping rule) is kept in `outputs_run1/`.
- **Re-running a notebook skips runs that already finished** (each run folder has a `summary.json` or `log.json`).
- **Decisions are passed between notebooks** in `outputs/choices.json`.
- **Quick test on any machine:** set the environment variable `P4_CONFIG` to a smaller copy of `config.yaml` (fewer industries, a shorter context, fewer steps).

## Colab
```python
from google.colab import drive; drive.mount('/content/drive')
%cd /content/drive/MyDrive/<path>/P4v3/notebooks
%pip install -q chronos-forecasting==2.3.2 arch==8.0.0
```
Then open each notebook in order and run all cells.

## Layout
```
config.yaml           all settings, grouped by step
src/                  tokenizer, tiny_model, batches, step_sizes, scaling_laws, train_base, sft, forecast,
                      public_chronos, evaluate, metrics, stats_tests, garch_*, random_walk, vol_clustering, data
notebooks/            0_setup … 8_final
outputs/              one folder per step + forecasts/ + choices.json
```
