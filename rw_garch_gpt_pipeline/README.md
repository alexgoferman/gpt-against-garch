# P4v4: Stock Returns, a GPT against GARCH (class-code version, run locally)

Final state (2026-12-06, after class-GPU round 6): all steps run; 3.36M is the main GPT; GARCHs are refit monthly on a rolling 10-year window; fine-tuning (step 7) was dropped. `outputs/` holds the final results; `from_gpu/final/` holds the same results with the diagnostics and the executed notebooks. Report: `report/P4v4_report.pdf`; submission: `../Submission/`.

Team of three (Neel, Ziqi, Alex). This pipeline is my part: GARCH(1,1), GARCH(p,q) and the GPT trained from scratch. Chronos is a teammate's part; `src/public_chronos.py` and the Chronos cells in `0_setup` and `6b` still compute public Chronos, but my reports and figures leave it out.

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
| `4b_architectures` | three sizes from `architectures.sizes` (99K, 3.36M = main, 10.9M) | no | |
| `5b_train_bases` | one base model per size, `5b_train_base/base_<name>` | yes | finished runs are skipped |
| `6b_base_models` | all three as `gpt_base_<name>` vs RW, rolling GARCH(1,1), the picked GARCH(p,q), public Chronos | yes | Chronos computed once; needs `1g` first |
| `8_final` | all models, DM tests, σ vs \|r\| | no | |
| `demo` | the trained 3.36M GPT against the rolling GARCH(1,1) for one industry and day | no | CPU, ~20 s; needs `demo/gpt_base_3.36M.pt` |
| `demo/app.py` | demo page: (1) a day forecast of GARCH(1,1) and GPT 3.36M, computed live; (2) final test results of all nine models incl. fine-tuned Chronos, read from main's `final_results.ipynb` | no | `pip install -r demo/requirements.txt`, then from `P4v4/`: `streamlit run demo/app.py`; ~5 s per day forecast |

- **Stopping rule:** each training run in steps 2, 3 and 5b stops where validation loss is 12% above training loss, then trains 50% more steps for its plot (`outputs/<step>/<run>/losses.png`). The kept model (`best.pt`) is the lowest-validation checkpoint. Settings are under `train:` in `config.yaml`.
- **GPU results:** `from_gpu/final/` (`outputs/`, `diagnostics/`, and the executed notebook of each step in `notebooks/`).
- **Re-running a notebook skips runs that already finished** (each run folder has a `summary.json` or `log.json`).
- **Decisions are passed between notebooks** in `outputs/choices.json`.
- **Quick test on any machine:** set the environment variable `P4_CONFIG` to a smaller copy of `config.yaml` (fewer industries, a shorter context, fewer steps).

## Running locally
1. Install torch with CUDA for your GPU (https://pytorch.org/get-started/locally/), then run `0_setup` once (it installs `requirements.txt`).
2. Start Jupyter so that each notebook runs from `P4v4/notebooks` (the notebooks import `src/` from one folder up).
3. Open each notebook in order and run all cells (`0_setup`, `1_data`, `1e`, `1f`, `1g`, `2`, `3`, `4b`, `5b`, `6b`, `8_final`). `run_all` runs them in this order.

## Demo page on Streamlit Community Cloud
1. The repository needs everything in `demo/`: `app.py`, `live.py`, `results.py`, `requirements.txt`, `.streamlit/config.toml`, `data/final_results.ipynb` and `gpt_base_3.36M.pt`.
2. On share.streamlit.io: Create app → repository `alexgoferman/gpt-against-garch`, the branch, main file `rw_garch_gpt_pipeline/demo/app.py`; Advanced settings → Python 3.12.
3. Streamlit installs `demo/requirements.txt` (the file next to `app.py`; CPU-only torch) and reads `demo/.streamlit/config.toml`. On first start the page downloads the French data file (4 MB zip) into `dataset/`, which is not in git; the file is the same 202609 vintage the project used.

## Layout
```
config.yaml           all settings, grouped by step
src/                  tokenizer, tiny_model, batches, step_sizes, scaling_laws, train_base, forecast,
                      public_chronos, evaluate, metrics, stats_tests, garch_*, random_walk, vol_clustering, data
notebooks/            0_setup … 6b, 8_final, demo (no step 7: fine-tuning was dropped)
outputs/              one folder per step + forecasts/ + choices.json (final results)
from_gpu/final/       final results copied back from the class GPU: outputs, diagnostics, executed notebooks
demo/                 demo page: app.py, live.py (day forecasts), results.py + data/final_results.ipynb (final results from main),
                      gpt_base_3.36M.pt (13 MB), requirements.txt and .streamlit/config.toml (light theme) for Streamlit Cloud
report/               working report, figure scripts (make_figures_r6.py, make_samples_r6.py, make_diagrams_r6.py)
end_to_end_flow_final.png, project_structure_final.png   pipeline diagrams (report/make_diagrams_r6.py)
```
