# Stock Returns: a GPT against GARCH

**Advanced Simulation Methods | Rutgers University | Fall 2026**

## 1. Project Overview

This project investigates whether time-series language models can compete with traditional statistical models in probabilistic financial return forecasting, with particular emphasis on volatility prediction and distributional accuracy. We compare a pretrained model (Chronos, zero-shot and fine-tuned) and a GPT trained from scratch against GARCH and a random-walk floor.

![Combined pipeline](docs/architecture.png)

The repository has two parts that share the same data split and the same forecast format:

| Folder | Contents |
|---|---|
| `shared/` | Data preprocessing, shared loader and split, random walk |
| `chronos/` | Chronos zero-shot and fine-tuning, checkpoint selection (see `chronos/GUIDE.md`) |
| `P4v4/` | Random walk, GARCH(p,q)-t, public Chronos (exact method), GPT from scratch, evaluation (step 8). See `P4v4/README.md` and `P4v4/BLUEPRINT.md` |
| `archive/P4v3/` | Earlier Colab version of `P4v4/` with the same code, kept for reference |

## 2. Research Questions

- Can Chronos produce predictive distributions comparable to GARCH?
- Does fine-tuning Chronos on financial returns improve forecasting performance?
- Can a small GPT trained from scratch on returns match GARCH?
- Can these models capture volatility clustering?
- How does forecasting performance differ between value-weighted and equal-weighted portfolios?
- Are differences in model performance statistically significant?

## 3. Data

### 3.1 Data Source
- Kenneth French Data Library — 49 Industry Portfolios (Daily), 1926-07 to 2026-09
- Value-weighted returns (all current results)
- Equal-weighted returns (planned)

### 3.2 Data Preprocessing
- Missing values (−99.99 / −999) set to NaN
- `shared/preprocess.py` + `shared/data_utils.py` (decimal returns) and `P4v4/src/data.py` (percent returns) produce the same splits

### 3.3 Data Partitioning

| Dataset | Period | Days | Use |
|---|---|---|---|
| Training | 1926-07 – 2010 | 22,379 | The only data used to estimate or train anything |
| Validation | 2011 – 2015 | 1,258 | Model selection only |
| Testing | 2016-01 – 2026-09 | 2,701 (132,349 industry-days) | Scoring only, run once |

Chronos fine-tuning uses 1970–2010 of the training period.

## 4. Forecasting Models

| Model | Project task | Code | Status |
|---|---|---|---|
| Random walk | 4 · floor | `shared/random_walk.py`; same spec in `P4v4/src/random_walk.py` | Done, test results below |
| GARCH(1,1)-t, rolling, monthly refit | 2 · benchmark | to add | **Required, not built yet** |
| GARCH(p,q)-t, BIC order, fit once | extra | `P4v4/src/garch_order.py`, `garch_model.py` | Done, test forecasts saved |
| Zero-shot Chronos | 3a · no training | `chronos/src/chronos_zero_shot.py` (sampled); final: `P4v4/src/public_chronos.py` (exact) | Sampled run done; exact run next (~6 min) |
| Fine-tuned Chronos | 3b · trained on returns | `chronos/src/prepare_finetune_data.py`, `chronos/configs/`; forecasts as for 3a | Trained; sampled run done; exact run next (~6 min) |
| GPT from scratch | extra | `P4v4/src/` (tokenizer, train_base, sft, forecast) | Steps 1–2 done; steps 3–7 to redo |

Both Chronos models use the exact method for the final table (see §4.3).

### 4.1 Random Walk
- Uses the same decimal daily industry returns as Chronos through `load_french49()`, with value- or equal-weighted portfolios.
- For each date and industry, estimates volatility as the sample standard deviation of the previous 252 trading rows, requiring at least 126 valid returns. The target day's return is excluded.
- The one-day-ahead predictive distribution is normal with mean zero and the estimated volatility as its standard deviation. `shared/random_walk.py` exposes `forecast(table="value")`, which returns date-by-industry tables for both parameters. Slice these tables by forecast period after computing them so the first forecast can use earlier history.
- `P4v4/src/random_walk.py` implements the same rule (window 252, at least 126 returns) in percent units and writes the shared forecast table.

### 4.2 GARCH-t
GARCH(1,1) is the p = q = 1 case of GARCH(p,q): σ²ₜ = ω + α ε²ₜ₋₁ + β σ²ₜ₋₁. Two versions:

- **GARCH(1,1)-t, required by the project:** per industry, Student-t errors, refit monthly on a rolling window. *To add.*
- **GARCH(p,q)-t, extra:** order (p, q) ∈ {1..7}² chosen per industry by BIC on ≤ 2010 (result p = 1, q = 1–7; q = 1 for only 3 industries); parameters fitted once, then filtered forward with fixed parameters. Shows whether one lagged variance is enough.

### 4.3 Zero-Shot Chronos (task 3a)
- Pretrained `amazon/chronos-t5-mini` (20M; `chronos-t5-tiny`, 8M, as an extra), no training
- Context: past 512 days; Chronos's own mean scaling
- Two ways to turn the model's output into a distribution. Same model and same input; they differ in how the distribution is read out and scored:

| | Sampled (`chronos/src/chronos_zero_shot.py`) | Exact (`P4v4/src/public_chronos.py`) |
|---|---|---|
| Predictive distribution | 100 random draws from the next-token probabilities | Probabilities of all 4,096 bins → exact mean, σ and 99 quantiles |
| Truncation | `top_k = 1000`, chosen on validation | none |
| Randomness | Results vary slightly between runs | Deterministic |
| Output | npz `samples[days, 49, 100]`, decimal returns | parquet, one row per (date, industry), percent returns |
| CRPS | From the 100 samples | Pinball loss over the 99 quantiles, as for every other model |
| Time, full test period (M4 Max) | ~1.4 h per model | ~6 min per model |

- **Decision: the final table uses the exact method for both Chronos models.** It is scored with the same rule as the random walk and GARCH, has no sampling error, needs no `top_k`, and is about 14× faster.
- The sampled runs are kept as an experiment record. They show why default sampling fails: Chronos's default `top_k = 50` makes forecasts about 10× too narrow for daily returns.
- The fine-tuned checkpoint runs through the same `public_chronos.forecast()`, loaded with `ChronosPipeline.from_pretrained(<checkpoint path>)`.
- Apple GPU (MPS) note: `public_chronos.py` converts probabilities to float64 on the device, which MPS does not support. Moving them to the CPU first (`.cpu().double()`) fixes it with identical results on CUDA.

### 4.4 Fine-Tuned Chronos (task 3b)
- Start from `chronos-t5-mini` weights; train on 1970–2010 value-weighted returns (Amazon's `train.py`)
- Learning rates 1e-5 / 3e-5 / 1e-4 × 5,000 steps; checkpoints every 1,000 steps
- Checkpoint selection on validation CRPS: lr 1e-4, step 2000 (`chronos/results/best_checkpoint.txt`)
- Validation loss keeps falling with steps (no overfitting)
- Checkpoint selection was done with sampled CRPS; the top three were within 0.1 bp. It can be re-checked on validation with the exact method (~3 min per checkpoint).

### 4.5 GPT from Scratch (extra)
- One token per day: return ÷ industry scale into V − 10 bins, plus dequantization noise
- Step sizes → scaling laws → architecture → base model (AdamW, cosine) → SFT (answers only / worked volatility step)
- Details in `P4v4/BLUEPRINT.md`

## 5. Experimental Methodology

### 5.1 Rolling Forecasting Framework
Every model forecasts each test day from data strictly before that day.

### 5.2 One-Day-Ahead Predictive Distributions
Each model writes one table per period: index (date, industry), columns mean, σ and 99 quantiles (`P4v4/src/forecast_format.py`, parquet). Both Chronos models write this table directly with the exact method. Older sampled forecasts in `src/` (`.npz`, decimal returns) can be converted with `forecast_format.from_samples` after multiplying by 100. Units matter for QLIKE: percent and decimal returns shift QLIKE by a constant (log 10⁴ ≈ 9.21), so every row must use the same units.

### 5.3 Prevention of Data Leakage
Nothing after 2010 is used to estimate or train. Validation is used only for selection, and the test period is scored once.

### 5.4 Computational Resources
- Chronos fine-tuning and forecasts: Apple M4 Max (MPS, float32)
- GPT: steps 1–2 on Colab T4, step 3 onward on a local GPU (`P4v4/`)
- Jetstream2 GPU available for reruns (CUDA config `chronos/configs/chronos-t5-mini-finetune.yaml`)

### 5.5 Training Experiments
- Chronos: `chronos/notebooks/chronos_pipeline_steps.ipynb`, `chronos/notebooks/chronos_results.ipynb`
- GPT: `P4v4/notebooks/0_setup` … `8_final`, results in `P4v4/report/`

## 6. Evaluation Metrics

Implemented in `P4v4/src/metrics.py`, the same rule for every model:

- Continuous Ranked Probability Score (CRPS), as 2 × mean pinball loss over the 99 quantiles
- 90% and 95% prediction interval coverage
- QLIKE volatility loss
- Directional accuracy (hit rate)
- Leftover volatility clustering (Ljung–Box on squared standardized residuals)

## 7. Statistical Inference

`P4v4/src/stats_tests.py`:

- Diebold–Mariano tests with Newey–West variance, each model vs GARCH and vs random walk
- Pooled: average the loss differential across the 49 industries each day, then test over days (handles cross-industry dependence)
- Per industry: share of industries where a model is significantly better / worse

## 8. Results

### 8.1 Overall Model Comparison (test, value-weighted)

| Model | CRPS | 90% Coverage | 95% Coverage | QLIKE |
|---|---|---|---|---|
| Random Walk | 0.008268 | 89.18% | 92.76% | -7.4208 |
| GARCH(1,1)-t (rolling, monthly refit) | TBD | TBD | TBD | TBD |
| GARCH(p,q)-t (extra) | TBD | TBD | TBD | TBD |
| Zero-Shot Chronos (mini), exact | TBD | TBD | TBD | TBD |
| Fine-Tuned Chronos, exact | TBD | TBD | TBD | TBD |
| GPT from scratch (extra) | TBD | TBD | TBD | TBD |

Random walk: decimal returns (CRPS 0.008268 = 82.68 bp). Before the final table, every row will be rescored with the shared metrics in `P4v4/src/metrics.py`, in the same units.

### 8.1b Chronos: sampled vs. exact method (test, value-weighted)

Same model and checkpoint, two ways of reading out the distribution (§4.3). The exact rows are the ones in §8.1. The sampled rows are scored from the 100 samples and are not on the same CRPS rule as §8.1.

| Model | Method | Code | CRPS (bp) | 90% Coverage | 95% Coverage | QLIKE |
|---|---|---|---|---|---|---|
| Zero-Shot Chronos | sampled, 100 draws, `top_k = 1000` | `chronos/src/chronos_zero_shot.py` | 82.02 | 86.8% | – | – |
| Zero-Shot Chronos | exact quantiles | `P4v4/src/public_chronos.py` | TBD | TBD | TBD | TBD |
| Fine-Tuned Chronos | sampled, 100 draws, `top_k = 1000` | `chronos/src/chronos_zero_shot.py --model` | 81.09 | 85.4% | – | – |
| Fine-Tuned Chronos | exact quantiles | `P4v4/src/public_chronos.py` + checkpoint | TBD | TBD | TBD | TBD |

- Sampled: fine-tuned is better in all 11 years and all 49 industries (DM t = 4.57). See `chronos/results/test_chronos.csv`.
- With m = 100 samples, the sample CRPS is biased up by about 0.7 bp, and a perfectly calibrated model covers about 88.2% (not 90%) of outcomes with its 5%–95% sample quantiles. The exact method has neither effect, so the exact rows should be slightly better.
- Check: the exact and sampled rows of each model should be close. A large gap means one of the two pipelines has a bug.

### 8.2 Value-Weighted vs. Equal-Weighted Returns
### 8.3 Industry-Level Performance
### 8.4 Performance Across Volatility Regimes
### 8.5 Volatility Forecasting Through 2020
### 8.6 Directional Predictability
### 8.7 Statistical Significance

## 9. Discussion

- Interpretation of experimental results
- Strengths and weaknesses of each model
- Benefits of financial fine-tuning
- Training data limitations
- Computational limitations
- Potential sources of bias

## 10. Conclusion and Future Work

## 11. Repository Structure

```text
gpt-against-garch/
├── README.md
├── data/                     # raw/ and processed/ (not in git)
├── shared/                   # used by several parts
│   ├── preprocess.py         # raw French CSV -> data/processed/returns_{vw,ew}.csv
│   ├── data_utils.py         # shared loader and split (decimal returns)
│   └── random_walk.py        # random-walk baseline (mean 0, 252-day σ)
├── chronos/                  # Chronos zero-shot and fine-tuning (run commands from this folder)
│   ├── GUIDE.md              # how to run, step by step
│   ├── requirements.txt
│   ├── configs/              # fine-tuning configs (Mac and CUDA)
│   ├── src/                  # chronos_zero_shot.py (sampled), prepare_finetune_data.py,
│   │                         # validation_loss.py, score_forecasts.py
│   ├── notebooks/            # pipeline steps and results
│   ├── results/              # result tables (forecasts/ not in git)
│   ├── checkpoints/          # fine-tuned models (not in git)
│   └── chronos-forecasting/  # Amazon's training code (not in git)
├── P4v4/                     # baselines, public Chronos, GPT from scratch, evaluation (local GPU)
│   ├── README.md, BLUEPRINT.md, config.yaml, requirements.txt
│   ├── src/                  # random_walk, garch_*, public_chronos, tokenizer, tiny_model,
│   │                         # train_base, sft, forecast, forecast_format, metrics, stats_tests, evaluate
│   ├── notebooks/            # 0_setup … 8_final
│   └── report/               # results so far
├── docs/                     # architecture.png / .svg
└── archive/                  # P4v3/ (earlier Colab version of P4v4), old status page
```

`archive/P4v3/` is the earlier Colab version of `P4v4/` (same `src/`), kept for reference.

## 12. Installation and Reproducibility

### 12.1 Environment Setup
- Chronos part: Python ≥ 3.11, `pip install -r chronos/requirements.txt` (see `chronos/GUIDE.md`)
- P4v4: `pip install -r P4v4/requirements.txt` (local GPU instructions in `P4v4/README.md`)

### 12.2 Data Preparation
```bash
python shared/preprocess.py
cd chronos && python src/prepare_finetune_data.py --start 1970-01-01   # Chronos fine-tuning data
```

### 12.3 Model Training
```bash
cd chronos
python chronos-forecasting/scripts/training/train.py --config configs/chronos-t5-mini-finetune.yaml
```
GPT: run `P4v4/notebooks/` in order.

### 12.4 Running the Evaluation
`P4v4/notebooks/8_final.ipynb` scores every forecast table in `P4v4/outputs/forecasts/<split>/`.

## 13. References

- Kenneth French Data Library
- Chronos: Learning the Language of Time Series (Ansari et al., 2024)
- GARCH (Bollerslev, 1986)
- Comparing Predictive Accuracy (Diebold and Mariano, 1995)

## 14. Contributors

*To be completed.*
