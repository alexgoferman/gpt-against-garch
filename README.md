# Stock Returns: a GPT against GARCH

**Advanced Simulation Methods | Rutgers University | Fall 2026**

## 1. Project Overview

Can a time-series language model forecast daily returns? It should fail at the direction and may succeed at the volatility. We compare Chronos (zero-shot and fine-tuned) and a GPT trained from scratch against GARCH, with a random walk as the floor, on probabilistic one-day-ahead forecasts.

![Combined pipeline](guides_and_architecture/architecture.png)

## 2. Research Questions

- Can Chronos produce predictive distributions comparable to GARCH(1,1)?
- Does fine-tuning Chronos on financial returns improve forecasting performance?
- Can a small GPT trained from scratch on returns match GARCH?
- Can these models capture volatility clustering?
- How does forecasting performance differ between value-weighted and equal-weighted portfolios?
- Are differences in model performance statistically significant?

## 3. Data

- Kenneth French Data Library, 49 Industry Portfolios, daily, 1926-07 to 2026-09. Value-weighted returns (equal-weighted planned).
- Missing values (−99.99 / −999) are set to NaN.

| Split | Period | Days | Use |
|---|---|---|---|
| Train | 1926-07 – 2010 | 22,379 | The only data used to estimate or train anything |
| Validation | 2011 – 2015 | 1,258 | Model selection only |
| Test | 2016-01 – 2026-09 | 2,701 (132,349 industry-days) | Scoring only, run once |

Chronos fine-tuning uses 1970–2010 of the training period.

## 4. Forecasting Models

| Model | Role | Code | Status |
|---|---|---|---|
| Random walk | floor | `baselines/random_walk.py` | Done |
| GARCH(1,1)-t, rolling window, monthly refit | benchmark | `baselines/` (to add) | In progress |
| GARCH(p,q)-t, BIC order, fit once | extra | `rw_garch_gpt_pipeline/src/garch_*.py` | Done |
| Zero-shot Chronos | no training | `chronos/src/chronos_exact.py` | Done |
| Fine-tuned Chronos | trained on returns | `chronos/` (training), `chronos/src/chronos_exact.py --model` | Done |
| GPT from scratch | extra | `rw_garch_gpt_pipeline/` | Steps 1–2 done; 3–7 to redo |

### 4.1 Random Walk
Zero mean, normal, σ = standard deviation of the previous 252 trading days (at least 126 valid returns; the target day excluded). `rw_garch_gpt_pipeline/src/random_walk.py` implements the same rule and gives identical σ.

### 4.2 GARCH-t
GARCH(1,1) is the p = q = 1 case of GARCH(p,q): σ²ₜ = ω + α ε²ₜ₋₁ + β σ²ₜ₋₁.

- **GARCH(1,1)-t (required):** per industry, Student-t errors, refit monthly on a rolling window.
- **GARCH(p,q)-t (extra):** order (p, q) ∈ {1..7}² by BIC on ≤ 2010 (p = 1, q = 1–7; q = 1 for only 3 industries); fitted once, then filtered forward. Shows whether one lagged variance is enough.

### 4.3 Chronos (zero-shot and fine-tuned)
- Model: `amazon/chronos-t5-mini` (20M parameters); `chronos-t5-tiny` (8M) as an extra. Context: past 512 days, Chronos's own mean scaling.
- **Forecasts:** from the next-token probabilities of all 4,096 bins, the exact mean, σ and 99 quantiles (no sampling, no top-k cutoff). `chronos/src/chronos_exact.py` runs the public models and the fine-tuned checkpoint (`--model`). It is the same method as `rw_garch_gpt_pipeline/src/public_chronos.py` (notebook 6); the two give identical output.
- **Fine-tuning (on Jetstream2):** start from the `chronos-t5-mini` weights; train on 1970–2010 value-weighted returns with Amazon's `train.py`; learning rates 1e-5 / 3e-5 / 1e-4 × 5,000 steps, a checkpoint every 1,000 steps. Validation loss keeps falling (no overfitting; `chronos/results/loss_by_checkpoint_jetstream2.csv`).
- **Checkpoint selection:** exact-method CRPS on the full validation period for all 15 checkpoints (`val_exact_jetstream2.csv`). Chosen: lr 1e-4, step 4000 (69.85 bp; zero-shot 70.88 bp). The top seven are within 0.22 bp, so the exact step matters little; lr 1e-4 is best throughout. An earlier training run on an M4 Max also picked lr 1e-4 (step 2000) and scored 80.63 bp on the test period.
- **Sampling, earlier experiments:** the first Mac runs used 100 sampled draws per forecast (`chronos/src/chronos_zero_shot.py`). Chronos's default `top_k = 50` made those forecasts about 10× too narrow (90% intervals covered 16–27%); `top_k = 1000` fixed it. The exact method needs no `top_k` and has no sampling error.

Steps and commands: `guides_and_architecture/chronos_guide.md`.

### 4.4 GPT from Scratch (extra)
One token per day (return ÷ industry scale into V − 10 bins, plus dequantization noise). Step sizes → scaling laws → architecture → base model → SFT (answers only / worked volatility step). Design: `rw_garch_gpt_pipeline/BLUEPRINT.md`.

## 5. Methodology

- **Rolling one-day-ahead forecasts:** each test day is forecast from data strictly before that day.
- **One forecast table per model:** index (date, industry); columns mean, σ and 99 quantiles; percent returns (`rw_garch_gpt_pipeline/src/forecast_format.py`, parquet). Every model uses the same units, since QLIKE shifts by a constant between percent and decimal returns.
- **No leakage:** nothing after 2010 is used to estimate or train; validation only selects; the test period is scored once.
- **Compute:** all final runs on Jetstream2 (one GPU instance, CUDA) — see §10.

## 6. Evaluation

Same rules for every model (`rw_garch_gpt_pipeline/src/metrics.py`, `stats_tests.py`):

- CRPS (2 × mean pinball loss over the 99 quantiles), 90% and 95% interval coverage, QLIKE, directional hit rate, leftover volatility clustering (Ljung–Box on squared standardized residuals)
- Diebold–Mariano tests with Newey–West variance, each model vs GARCH and vs the random walk: pooled (loss differential averaged over the 49 industries each day) and per industry
- Predicted σ vs realized |r| through 2020

Run by `rw_garch_gpt_pipeline/notebooks/8_final`, or `evaluation/score_tables.py` for any set of forecast tables.

## 7. Results

### 7.1 Overall Model Comparison (test, value-weighted, Jetstream2)

| Model | CRPS (bp) | 90% Coverage | 95% Coverage | QLIKE |
|---|---|---|---|---|
| Random walk | 82.63 | 90.5% | 93.9% | 1.790 |
| GARCH(1,1)-t | TBD | TBD | TBD | TBD |
| Zero-shot Chronos (mini) | 81.57 | 89.8% | 94.3% | 1.621 |
| Fine-tuned Chronos | **80.50** | 88.8% | 93.9% | **1.576** |
| GARCH(p,q)-t (extra) | TBD | TBD | TBD | TBD |
| Zero-shot Chronos (tiny, extra) | 81.88 | 91.1% | 95.2% | 1.625 |
| GPT from scratch (extra) | TBD | TBD | TBD | TBD |

132,349 forecasts (2,701 days × 49 industries); percent returns, so QLIKE is in percent² units; lower CRPS and QLIKE are better. Trained, selected and run on the class A100 (`chronos/run_jetstream2_train.sh`), scored with `evaluation/score_tables.py`: `chronos/results/test_final_jetstream2.csv`, DM tests in `test_final_jetstream2_dm.csv`, environment in `environment_jetstream2.txt`.

- Diebold–Mariano on CRPS (negative = first model better): zero-shot vs random walk −4.70, fine-tuned vs random walk −6.22, fine-tuned vs zero-shot −5.97, tiny vs mini +4.63; all significant at 1%. On QLIKE the same comparisons give −2.73, −3.02 and −3.36 (tiny vs mini not significant).
- Directional hit rate: 50.9–52.3% for the three Chronos models.
- The public models give the same numbers on an Apple M4 Max (float32, `test_exact_preview.csv`) within 0.003 bp.

Earlier results with other scoring rules, kept for reference: random walk (earlier scoring, decimal returns) CRPS 82.68 bp, 90% / 95% coverage 89.18% / 92.76%; Chronos with 100 sampled draws (`chronos/results/test_chronos.csv`), zero-shot 82.02 bp, fine-tuned 81.09 bp, fine-tuned better in all 11 years and all 49 industries (DM t = 4.57).

### 7.2 Value-Weighted vs. Equal-Weighted Returns
### 7.3 Industry-Level Performance
### 7.4 Performance Across Volatility Regimes
### 7.5 Volatility Forecasting Through 2020
### 7.6 Directional Predictability
### 7.7 Statistical Significance

## 8. Discussion

- Interpretation of experimental results
- Strengths and weaknesses of each model
- Benefits of financial fine-tuning
- Training data limitations
- Potential sources of bias

## 9. Conclusion and Future Work

## 10. Running the Project on Jetstream2

The class GPU (A100, 10 GB) is turned on and off at the class portal; see the class GPU guide for signing in and the SSH login. All teammates share one account, so each works in their own folder (for example `~/ziqi-gpt-against-garch`). PyTorch and Transformers are preinstalled in the shared `~/env`; do not reinstall torch or change `~/env`.

**Chronos (one script).** Clone the repository on the machine, upload the fixed data copy to `data/raw/49_Industry_Portfolios_Daily.csv` (not in git), then:
```bash
tmux new -s yourname
bash chronos/run_jetstream2_train.sh 2>&1 | tee run_train.log
```
It sets up a project `.venv` that reuses torch from `~/env` and installs `requirements.txt` into the `.venv` only (`chronos/jetstream2_env.sh`), records the environment, fine-tunes the three learning rates, records the loss, picks the checkpoint on the validation period, forecasts the test period with zero-shot mini, tiny and the chosen checkpoint, and scores them. About 35 minutes (~10 credits); a rerun skips finished training and forecasts. `chronos/run_jetstream2.sh` only forecasts and scores, for an existing checkpoint.

**Full run order**
```bash
python data/preprocess.py                                          # 1. data
# 2. random walk + GARCH(p,q): rw_garch_gpt_pipeline/notebooks/1_data
# 3. GARCH(1,1)-t monthly refit: baselines/ (in progress)
bash chronos/run_jetstream2_train.sh                               # 4. Chronos
# 5. GPT: rw_garch_gpt_pipeline/notebooks/2_step_sizes … 7_sft_and_cot
# 6. all models together: rw_garch_gpt_pipeline/notebooks/8_final, or
python evaluation/score_tables.py chronos/results/forecasts/*_value_test.parquet rw_garch_gpt_pipeline/outputs/forecasts/test/*.parquet --out evaluation/test_scores.csv
```
Before leaving, check `tmux ls` and `nvidia-smi` for teammates' runs, then turn the machine off at the portal (1 hour = 16 credits).

## 11. Repository Structure

```text
gpt-against-garch/
├── README.md
├── requirements.txt           # one pinned environment (install torch first)
├── data/                      # preprocess.py, data_utils.py (loader and split); raw/, processed/ not in git
├── baselines/                 # random_walk.py; GARCH(1,1) to add
├── chronos/                   # Chronos (run commands from this folder)
│   ├── run_jetstream2_train.sh  # full Chronos pipeline on the class GPU (train, select, forecast, score)
│   ├── src/                   # chronos_exact.py (final forecasts), prepare_finetune_data.py,
│   │                          # validation_loss.py, chronos_zero_shot.py and score_forecasts.py (sampled)
│   ├── configs/               # fine-tuning configs
│   ├── notebooks/             # pipeline steps and results
│   └── results/               # result tables; forecasts/, checkpoints/, chronos-forecasting/ not in git
├── rw_garch_gpt_pipeline/     # random walk + GARCH(p,q), GPT from scratch, evaluation
│   ├── src/  notebooks/       # notebooks 0–8 run in order (below)
│   ├── config.yaml            # settings; src/, notebooks/, config.yaml and outputs/ must stay together
│   ├── BLUEPRINT.md  report/  # GPT design notes, progress report
│   └── requirements.txt       # points to the root requirements.txt
├── evaluation/                # score_tables.py: score any models' forecast tables
├── guides_and_architecture/   # architecture map, chronos_guide.md
└── archive/                   # earlier versions (P4v3, P4v4), old files
```

| Notebook (`rw_garch_gpt_pipeline/notebooks/`) | Covers |
|---|---|
| `0_setup` | Install packages, download public Chronos |
| `1_data` | Time split, volatility clustering, random walk and GARCH(p,q)-t forecasts, GPT tokenizer |
| `2_step_sizes` … `5_train_base` | GPT: learning rate, scaling laws, architecture, base training |
| `6_base_model` | GPT forecasts; public Chronos tiny / mini |
| `7_sft_and_cot` | GPT SFT |
| `8_final` | All models: scores, DM tests, σ vs \|r\| plot |

## 12. References

- Kenneth French Data Library
- Chronos: Learning the Language of Time Series (Ansari et al., 2024)
- GARCH (Bollerslev, 1986)
- Comparing Predictive Accuracy (Diebold and Mariano, 1995)

## 13. Contributors

*To be completed.*
