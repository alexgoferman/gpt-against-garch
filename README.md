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

| Model | Project task | Code | Status |
|---|---|---|---|
| Random walk | 4 · floor | `baselines/random_walk.py` | Done |
| GARCH(1,1)-t, rolling window, monthly refit | 2 · benchmark | `baselines/` (to add) | **Required, not built yet** |
| GARCH(p,q)-t, BIC order, fit once | extra | `rw_garch_gpt_pipeline/src/garch_*.py` | Done |
| Zero-shot Chronos | 3a · no training | `chronos/src/chronos_exact.py` | Ready to run |
| Fine-tuned Chronos | 3b · trained on returns | `chronos/` (training), `chronos/src/chronos_exact.py --model` | Trained; ready to run |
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
- **Fine-tuning:** start from the `chronos-t5-mini` weights; train on 1970–2010 value-weighted returns with Amazon's `train.py`; learning rates 1e-5 / 3e-5 / 1e-4 × 5,000 steps. Validation loss keeps falling (no overfitting). Chosen checkpoint: lr 1e-4, step 2000 (`chronos/results/best_checkpoint.txt`), by validation CRPS; the top three were within 0.1 bp.
- **Sampling, earlier experiments:** checkpoint selection used 100 sampled draws per forecast (`chronos/src/chronos_zero_shot.py`). Chronos's default `top_k = 50` made those forecasts about 10× too narrow (90% intervals covered 16–27%); `top_k = 1000` fixed it. The exact method needs no `top_k` and has no sampling error.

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

| Model | CRPS | 90% Coverage | 95% Coverage | QLIKE |
|---|---|---|---|---|
| Random walk | TBD | TBD | TBD | TBD |
| GARCH(1,1)-t | TBD | TBD | TBD | TBD |
| Zero-shot Chronos (mini) | TBD | TBD | TBD | TBD |
| Fine-tuned Chronos | TBD | TBD | TBD | TBD |
| GARCH(p,q)-t (extra) | TBD | TBD | TBD | TBD |
| Zero-shot Chronos (tiny, extra) | TBD | TBD | TBD | TBD |
| GPT from scratch (extra) | TBD | TBD | TBD | TBD |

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

**Setup**
```bash
git clone https://github.com/alexgoferman/gpt-against-garch.git && cd gpt-against-garch
pip install torch                       # CUDA build for the instance's driver
pip install -r requirements.txt
git clone https://github.com/amazon-science/chronos-forecasting chronos/chronos-forecasting   # for fine-tuning only
```
Put the French CSV at `data/raw/49_Industry_Portfolios_Daily.csv` and at the path in `rw_garch_gpt_pipeline/config.yaml`. Copy the fine-tuned checkpoint to `chronos/checkpoints/lr1e-4/run-0/checkpoint-2000/` (or retrain, below).

**Run order**
```bash
python data/preprocess.py                                          # 1. data
# 2. random walk + GARCH(p,q): rw_garch_gpt_pipeline/notebooks/1_data
# 3. GARCH(1,1)-t monthly refit: baselines/ (to add)
cd chronos                                                         # 4. Chronos
python src/prepare_finetune_data.py --start 1970-01-01             #    (only to retrain)
python chronos-forecasting/scripts/training/train.py --config configs/chronos-t5-mini-finetune.yaml
python src/chronos_exact.py --name chronos_mini_public
python src/chronos_exact.py --model amazon/chronos-t5-tiny --name chronos_tiny_public
python src/chronos_exact.py --model checkpoints/lr1e-4/run-0/checkpoint-2000 --name chronos_ft
cd ..
# 5. GPT: rw_garch_gpt_pipeline/notebooks/2_step_sizes … 7_sft_and_cot
# 6. scores, DM tests, plot: rw_garch_gpt_pipeline/notebooks/8_final, or
python evaluation/score_tables.py chronos/results/forecasts/*_value_test.parquet rw_garch_gpt_pipeline/outputs/forecasts/test/*.parquet --out chronos/results/test_scores.csv
```
Shelve or delete the instance when done; a running GPU instance keeps using SUs.

## 11. Repository Structure

```text
gpt-against-garch/
├── README.md
├── requirements.txt           # one pinned environment (install torch first)
├── data/                      # preprocess.py, data_utils.py (loader and split); raw/, processed/ not in git
├── baselines/                 # random_walk.py; GARCH(1,1) to add
├── chronos/                   # Chronos (run commands from this folder)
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
