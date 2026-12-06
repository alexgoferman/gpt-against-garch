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
- Are differences in model performance statistically significant?

## 3. Data

- Kenneth French Data Library, 49 Industry Portfolios, daily, 1926-07 to 2026-09. Value-weighted returns.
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
| GPT from scratch | extra | `rw_garch_gpt_pipeline/` | Done: 3 sizes; main model 3.36M |

### 4.1 Random Walk
For industry $j$ on day $t$, zero mean and the standard deviation of the previous 252 trading days (at least 126 valid returns; the target day excluded):

```math
r_{t,j} \mid \mathcal{F}_{t-1} \sim \mathcal{N}\!\left(0,\ \hat\sigma_{t,j}^2\right),
\qquad
\hat\sigma_{t,j} = \mathrm{sd}\left(r_{t-252,j}, \dots, r_{t-1,j}\right).
```

`rw_garch_gpt_pipeline/src/random_walk.py` implements the same rule and gives identical $\hat\sigma$.

### 4.2 GARCH-t
GARCH(1,1) is the $p = q = 1$ case of GARCH($p,q$). For each industry, with Student t shocks scaled to unit variance:

```math
r_t = \mu + \varepsilon_t, \qquad \varepsilon_t = \sigma_t z_t, \qquad z_t \sim t_\nu \text{ (unit variance)},
\qquad
\sigma_t^2 = \omega + \alpha\, \varepsilon_{t-1}^2 + \beta\, \sigma_{t-1}^2 .
```

The forecast for day $t$ uses returns up to $t-1$ only; its quantiles are $\mu + \sigma_t q_\alpha(t_\nu)\sqrt{(\nu-2)/\nu}$.

- **GARCH(1,1)-t (required):** per industry, Student-t errors, refit monthly on a rolling window.
- **GARCH(p,q)-t (extra):** order $(p, q) \in \lbrace 1, \dots, 7 \rbrace^2$ by BIC on ≤ 2010 ($p = 1$ everywhere, $q$ from 1 to 7; $q = 1$ for only 3 industries); fitted once, then filtered forward. Shows whether one lagged variance is enough.

### 4.3 Chronos (zero-shot and fine-tuned)
**Model.** `amazon/chronos-t5-mini` (20M parameters); `chronos-t5-tiny` (8M) as an extra. Context: the past $C = 512$ days.

**Tokens.** Each context is divided by its mean absolute value, and each scaled value becomes one of 4,094 equal bins on $[-15, 15]$ (plus 2 special tokens, 4,096 in all):

```math
s = \frac{1}{C}\sum_{i=1}^{C} \lvert x_i \rvert, \qquad \tilde x_i = \frac{x_i}{s}, \qquad
\text{token}(\tilde x_i) = k \ \text{ if } \ \tilde x_i \in \left[b_{k-1}, b_k\right), \quad b_k = -15 + \frac{30\,k}{4094}.
```

**Forecasts.** Exact, from the next-token probabilities $p_k$ over the bins with centres $c_k$ (no sampling, no top-k cutoff):

```math
\hat\mu = s\sum_k p_k c_k, \qquad \hat\sigma^2 = s^2\sum_k p_k c_k^2 - \hat\mu^2,
```

```math
\hat q_\alpha = s\, c_{k^*}, \qquad k^* = \min\Big\{k : \sum_{i \le k} p_i \ge \alpha\Big\}, \qquad \alpha \in \{0.01, \dots, 0.99\}.
```

`chronos/src/chronos_exact.py` runs the public models and the fine-tuned checkpoint (`--model`). It is the same method as `rw_garch_gpt_pipeline/src/public_chronos.py` (notebook 6); the two give identical output.

**Fine-tuning (on Jetstream2).** The pretraining objective, cross-entropy of the $H = 8$ label tokens and the end token given the context:

```math
\mathcal{L}(\theta) = -\frac{1}{N}\sum_{\text{windows}}\ \sum_{h=1}^{H+1} \log p_\theta\!\left(y_h \mid z_{1:C},\, y_{1:h-1}\right).
```

Start from the `chronos-t5-mini` weights; train on 1970–2010 value-weighted returns with Amazon's `train.py`; learning rates 1e-5 / 3e-5 / 1e-4 × 5,000 steps, a checkpoint every 1,000 steps. Validation loss keeps falling (no overfitting; `chronos/results/loss_by_checkpoint_jetstream2.csv`).

**Checkpoint selection.** Exact-method CRPS on the full validation period for all 15 checkpoints (`val_exact_jetstream2.csv`). Chosen: lr 1e-4, step 4000 (69.85 bp; zero-shot 70.88 bp). The top seven are within 0.22 bp, so the exact step matters little; lr 1e-4 is best throughout. An earlier development run also picked lr 1e-4 (step 2000; 80.63 bp on the test period).

**Sampling, development runs.** The development runs used 100 sampled draws per forecast (`chronos/src/chronos_zero_shot.py`). Chronos's default top-k sampling with $k = 50$ made those forecasts about 10× too narrow (90% intervals covered 16–27%); `top_k = 1000` fixed it. The exact method needs no `top_k` and has no sampling error. Development results: `chronos/notebooks/chronos_results.ipynb` (sections 1–6) and `chronos/results/`.

Steps and commands: `guides_and_architecture/chronos_guide.md`.

### 4.4 GPT from Scratch (extra)
One token per day (return ÷ industry scale into V − 10 bins, plus dequantization noise). Step sizes → scaling laws → architecture → base model. Design: `rw_garch_gpt_pipeline/BLUEPRINT.md`.

## 5. Methodology

- **Rolling one-day-ahead forecasts:** each test day is forecast from data strictly before that day.
- **One forecast table per model:** index (date, industry); columns mean, σ and 99 quantiles; percent returns (`rw_garch_gpt_pipeline/src/forecast_format.py`, parquet). Every model uses the same units, since QLIKE shifts by a constant between percent and decimal returns.
- **No leakage:** nothing after 2010 is used to estimate or train; validation only selects; the test period is scored once.
- **Compute:** all final runs on Jetstream2 (one GPU instance, CUDA) — see §10.

## 6. Evaluation

Same rules for every model (`rw_garch_gpt_pipeline/src/metrics.py`, `stats_tests.py`):

For a forecast distribution $F$ with quantiles $\hat q_\alpha$, mean $\hat\mu$ and standard deviation $\hat\sigma$, and the realized return $r$:

**CRPS**, from the 99 quantiles (the same rule for every model):

```math
\mathrm{CRPS}(F, r) = \int_{-\infty}^{\infty}\big(F(x) - \mathbb{1}\{x \ge r\}\big)^2 dx
\;\approx\; \frac{2}{99}\sum_{\alpha} \rho_\alpha\big(r - \hat q_\alpha\big),
\qquad \rho_\alpha(u) = \max\big(\alpha u,\ (\alpha - 1)\,u\big).
```

**Other scores:**

- **Coverage** of the 90% and 95% intervals: the share of days with $\hat q_{0.05} \le r \le \hat q_{0.95}$ (and $\hat q_{0.025}$, $\hat q_{0.975}$).
- **QLIKE**, a volatility loss: $\mathrm{QLIKE} = r^2/\hat\sigma^2 + \log \hat\sigma^2$.
- **Hit rate:** the share of days with $\mathrm{sign}(\hat\mu) = \mathrm{sign}(r)$ (zero returns and zero means left out).
- **Leftover volatility clustering:** Ljung–Box test on the squared standardized residuals $\big((r - \hat\mu)/\hat\sigma\big)^2$.
- **Volatility plot:** predicted $\hat\sigma$ against realized $|r|$ through 2020.

**Diebold–Mariano**, each model $A$ against GARCH and the random walk $B$, pooled over the 49 industries each day ($L$ = CRPS or QLIKE, $n$ test days):

```math
d_t = \frac{1}{49}\sum_{j=1}^{49}\left(L^{A}_{t,j} - L^{B}_{t,j}\right), \qquad
\mathrm{DM} = \frac{\bar d}{\sqrt{\hat\sigma^2_{\mathrm{NW}}/n}},
\qquad
\hat\sigma^2_{\mathrm{NW}} = \hat\gamma_0 + 2\sum_{k=1}^{K}\Big(1 - \frac{k}{K+1}\Big)\hat\gamma_k ,
```

with $\hat\gamma_k$ the autocovariance of $d_t$ at lag $k$ and $K = \lfloor 4 (n/100)^{2/9} \rfloor$. $\mathrm{DM} \lt 0$ means $A$ is better. The same test is also run per industry.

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

132,349 forecasts (2,701 days × 49 industries); percent returns, so QLIKE uses $\hat\sigma^2$ in percent²; lower CRPS and QLIKE are better. Trained, selected and run on the class A100 (`chronos/run_jetstream2_train.sh`), scored with `evaluation/score_tables.py`: `chronos/results/test_final_jetstream2.csv`, DM tests in `test_final_jetstream2_dm.csv`, environment in `environment_jetstream2.txt`.

- Diebold–Mariano on CRPS (negative = first model better): zero-shot vs random walk −4.70, fine-tuned vs random walk −6.22, fine-tuned vs zero-shot −5.97, tiny vs mini +4.63; all significant at 1%. On QLIKE the same comparisons give −2.73, −3.02 and −3.36 (tiny vs mini not significant).
- Directional hit rate: 50.9–52.3% for the three Chronos models.

Earlier results with other scoring rules, kept for reference: random walk (earlier scoring, decimal returns) CRPS 82.68 bp, 90% / 95% coverage 89.18% / 92.76%; Chronos with 100 sampled draws (`chronos/results/test_chronos.csv`), zero-shot 82.02 bp, fine-tuned 81.09 bp, fine-tuned better in all 11 years and all 49 industries (DM t = 4.57).

### 7.2 GPT Model Size
Three base GPTs were trained with the same data, vocabulary (256) and context (512 days). The main model is chosen on validation loss (2011–2015), fixed before any test score; all three are reported as a size comparison.

| Size | Blocks × width | Validation loss | Best step | Training time (A100) |
|---|---|---|---|---|
| 99K | 1 × 64 | 3.6974 | 3,000 | 93 s |
| **3.36M** | **4 × 256** | **3.6847** | 1,500 | 177 s |
| 10.9M | 6 × 384 | 3.6865 | 1,000 | 253 s |

- **Main model: 3.36M**, the lowest validation loss; it is also the smaller of the two near-tied sizes.
- The scaling-law fit on ≤ 2010 data points to about 12K parameters, but validation loss keeps falling up to 3.36M: with fixed data seen many times, the fit's best size does not carry over (`rw_garch_gpt_pipeline/BLUEPRINT.md`).
- Test scores of all three sizes are added to 7.1 once the GPT forecasts are scored with the other models; the main model stays the one chosen here, whatever the test scores show.

Sections 7.3–7.6 come from `evaluation/results_analysis.ipynb`, which scores every forecast table it finds with the shared rules. **7.3–7.5 are a preview**: random walk, zero-shot Chronos (mini, tiny) and the development fine-tuned run; GARCH, the GPT and the final fine-tuned run are added by rerunning the notebook once their forecast files are in place.

### 7.3 Industry-Level Performance
- Fine-tuned Chronos beats the random walk in all 49 industries, by 1.2 bp (Food) to 4.7 bp (FabPr); the gain is largest for Fin, Chips and FabPr.
- Zero-shot mini also beats the random walk in all 49; zero-shot tiny loses in four (Steel, Toys, Mines, Coal).
- To add: the comparison with GARCH(1,1) by industry.

### 7.4 Performance Across Volatility Regimes
Days are sorted into terciles of the market volatility over the previous 21 days, known before the day:

```math
v_t = \frac{1}{21}\sum_{k=1}^{21}\ \frac{1}{49}\sum_{j=1}^{49}\left\lvert r_{t-k,\,j}\right\rvert .
```

| CRPS (bp) | Calm | Normal | Turbulent |
|---|---|---|---|
| Random walk | 59.13 | 76.91 | 111.88 |
| Zero-shot Chronos | 58.63 | 75.78 | 110.32 |
| Fine-tuned Chronos | 58.04 | 75.02 | 108.85 |

- The gain over the random walk grows with volatility: 1.1 bp in calm periods, 3.0 bp in turbulent ones. By year it is largest in 2020 (143.1 → 134.1 bp) and near zero in 2022 (109.4 → 109.0 bp).
- To add: the same split for GARCH(1,1) and the GPT.

### 7.5 Volatility Forecasting Through 2020
- Predicted $\hat\sigma$ follows realized volatility: the correlation between $\hat\sigma$ and $|r|$ is 0.31 for the random walk, 0.44 for zero-shot and 0.48 for fine-tuned Chronos.
- Fine-tuned Chronos gets the level right on average: mean $\hat\sigma$ equals $\sqrt{\pi/2}$ times mean $|r|$ (for a normal return, $\mathbb{E}|r| = \sigma\sqrt{2/\pi}$); the random walk is 9% too high.
- In March 2020 Chronos reacts within days but peaks near 5% against about 7% realized; the random walk's 252-day window rises slowly and stays high through the rest of 2020.
- Figure: `evaluation/results_analysis.ipynb`, section 7.5. To add: GARCH(1,1).

### 7.6 Directional Predictability
Returns are almost uncorrelated from one day to the next, while their size is strongly persistent:

| Mean autocorrelation over 49 industries | r, lag 1 | r, lag 5 | \|r\|, lag 1 | \|r\|, lag 5 |
|---|---|---|---|---|
| Train ≤2010 | 0.038 | 0.006 | 0.317 | 0.266 |
| Test 2016+ | −0.052 | 0.025 | 0.266 | 0.230 |

- The sign of the lag-1 autocorrelation even flips between periods, so there is no stable pattern in direction to learn.
- 52.95% of test returns are positive, so always saying "up" is right 52.95% of the time. No model beats this: fine-tuned Chronos 52.3%, zero-shot 51.0%, tiny 50.9%. Fine-tuned Chronos mostly calls "up", which is where its hit rate comes from.
- The same models that fail on direction gain on volatility (7.5), as the project expected.

### 7.7 Statistical Significance
Diebold–Mariano tests for Chronos are in 7.1. To add: each model against GARCH(1,1) with the monthly rolling refit.

## 8. Discussion

*Draft. GARCH and GPT numbers are preliminary (rolling-refit run on the `p4v4` branch) until they are merged and scored with the other models.*

- **Where Chronos matches GARCH.** Fine-tuned Chronos reaches 80.50 bp CRPS against 80.60 bp for GARCH(1,1) refit monthly, and has a lower QLIKE (1.576 against 1.590). Whether this 0.10 bp gap is real needs the Diebold–Mariano test against GARCH(1,1) (7.7).
- **Where it loses.** Zero-shot Chronos is clearly worse than GARCH(1,1) (81.57 bp; DM +4.65 against the fixed-parameter GARCH(1,1)). Without training on returns, a general time-series model does not reach the classical benchmark. Fine-tuned Chronos's 90% intervals are slightly narrow (88.8% coverage).
- **Why direction is not predictable.** Day-to-day returns carry almost no autocorrelation, and its sign changes between periods (7.6); the volatility of returns is persistent. Every model improves on the random walk through σ, not through the mean.
- **What fine-tuning adds.** About 1 bp of CRPS (1.3%) over zero-shot, significant (DM −5.97), better in all 49 industries and largest in turbulent periods; model size helps too (mini beats tiny).
- **Limits.** Each industry is forecast from its own past only; the test period includes one extreme episode (2020) that carries much of the gain; only value-weighted portfolios are scored so far.
- **Avoiding bias.** Learning rate, checkpoint and every other choice were made on the validation period (2011–2015); the test period was scored once per final model.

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
# 5. GPT: rw_garch_gpt_pipeline/notebooks/2_step_sizes … 6_base_model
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
| `7_sft_and_cot` | GPT SFT (not part of the final results) |
| `8_final` | All models: scores, DM tests, σ vs \|r\| plot |

## 12. References

- Kenneth French Data Library
- Chronos: Learning the Language of Time Series (Ansari et al., 2024)
- GARCH (Bollerslev, 1986)
- Comparing Predictive Accuracy (Diebold and Mariano, 1995)

## 13. Contributors

*To be completed.*
