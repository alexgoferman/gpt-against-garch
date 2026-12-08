# Stock Returns: a GPT against GARCH

**Advanced Simulation Methods | Rutgers University | Fall 2026**

## 1. Project Overview

Can a time-series language model forecast daily returns? It should fail at the direction and may succeed at the volatility. We compare Chronos (zero-shot and fine-tuned) and a GPT trained from scratch against GARCH, with a random walk as the floor, on probabilistic one-day-ahead forecasts.

![Combined pipeline](guides_and_architecture/architecture.png)

**Live demo:** [gpt-against-garch.streamlit.app](https://gpt-against-garch.streamlit.app/) (Streamlit, runs in the browser).

**All results in one notebook:** [`final_results.ipynb`](final_results.ipynb) walks from the data through how each model was built and selected to every test score, test and figure, and ends with the answers.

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
| GARCH(1,1)-t, rolling window, monthly refit | benchmark | `baselines/garch_rolling.py`, `rw_garch_gpt_pipeline/src/garch_rolling.py` | Done |
| GARCH(p,q)-t, BIC order, monthly refit | extra | `baselines/garch_rolling.py --orders bic` | Done |
| Zero-shot Chronos | no training | `chronos/src/chronos_exact.py` | Done |
| Fine-tuned Chronos | trained on returns | `chronos/` (training), `chronos/src/chronos_exact.py --model` | Done |
| GPT from scratch | extra | `rw_garch_gpt_pipeline/` | Done: 3 sizes; main model 3.36M (validation) |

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

- **GARCH(1,1)-t (required):** per industry, Student-t errors, refit at the start of every test month on the previous 2,520 returns (about 10 years); 6,321 fits, all converged. Median fitted persistence $\alpha + \beta = 0.98$, median $\nu = 7$.
- **GARCH(p,q)-t (extra):** order $(p, q) \in \lbrace 1, \dots, 7 \rbrace^2$ by BIC on ≤ 2010 ($p = 1$ everywhere, $q$ from 1 to 7; $q = 1$ for only 3 industries); refit monthly on the same rolling window. Shows whether one lagged variance is enough. A third variant, $q$ re-chosen by BIC every month, picked $q = 1$ in every validation fit, so it equals GARCH(1,1).

Run (CPU, under a minute): `python baselines/garch_rolling.py` and `python baselines/garch_rolling.py --orders bic`; or notebooks `1e`, `1f`, `1g` in `rw_garch_gpt_pipeline/`. Fits are deterministic: these reproduce the class-GPU results exactly.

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
One token per day (return ÷ industry scale into V − 10 bins, plus dequantization noise). Step sizes → scaling laws → architecture → base model, each step chosen on validation loss. Three sizes trained (99K, 3.36M, 10.9M); the main model, 3.36M, has the lowest validation loss (7.2). Design: `rw_garch_gpt_pipeline/BLUEPRINT.md`.

## 5. Methodology

- **Rolling one-day-ahead forecasts:** each test day is forecast from data strictly before that day.
- **One forecast table per model:** index (date, industry); columns mean, σ and 99 quantiles; percent returns (`rw_garch_gpt_pipeline/src/forecast_format.py`, parquet). Every model uses the same units, since QLIKE shifts by a constant between percent and decimal returns.
- **No leakage:** nothing after 2010 is used to estimate or train; validation only selects; the test period is scored once.
- **Compute:** Chronos and the GPT trained and run on Jetstream2 (one A100 instance, CUDA); GARCH fits are deterministic and run on CPU — see §10.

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

Run by `evaluation/score_tables.py` for any set of forecast tables (and `rw_garch_gpt_pipeline/notebooks/8_final`); per-industry DM shares in `final_results.ipynb`.

## 7. Results

### 7.1 Overall Model Comparison (test, value-weighted)

| Model | CRPS (bp) | 90% Coverage | 95% Coverage | QLIKE | Leftover clustering |
|---|---|---|---|---|---|
| Random walk | 82.63 | 90.5% | 93.9% | 1.790 | 100% |
| **GARCH(1,1)-t, monthly rolling refit** | 80.60 | 89.5% | 94.6% | 1.590 | 6% |
| Zero-shot Chronos (mini) | 81.57 | 89.8% | 94.3% | 1.621 | 86% |
| Fine-tuned Chronos | **80.50** | 88.8% | 93.9% | 1.576 | 24% |
| GARCH(p,q)-t (extra) | 80.60 | 89.5% | 94.6% | 1.590 | 6% |
| Zero-shot Chronos (tiny, extra) | 81.88 | 91.1% | 95.2% | 1.625 | 84% |
| GPT from scratch, 3.36M (main, extra) | 80.82 | 90.2% | 95.1% | **1.569** | 12% |
| GPT 99K (size comparison) | 80.85 | 90.1% | 95.0% | 1.574 | 33% |
| GPT 10.9M (size comparison) | 80.53 | 90.7% | 95.2% | **1.569** | 14% |

132,349 forecasts (2,701 days × 49 industries); percent returns, so QLIKE uses $\hat\sigma^2$ in percent²; lower CRPS and QLIKE are better. Leftover clustering = share of industries where Ljung–Box (lag 10) on squared standardized residuals rejects at 5%. Chronos and the GPT were trained, selected and run on the class A100; every row is scored by the same code (`evaluation/score_tables.py` → `evaluation/results/test_final.csv`, DM tests in `test_final_dm.csv`).

- **Every model beats the random walk** on CRPS and QLIKE (DM p < 0.01 for all).
- **Fine-tuned Chronos has the lowest CRPS**; the GPTs have the lowest QLIKE.
- **The GPT's main model was chosen before the test** (7.2). On the test period the 10.9M model, nearly tied on validation, is better than 3.36M (80.53 against 80.82 bp, DM p = 0.005); we report both and keep 3.36M as the main model.
- Earlier development runs (sampled Chronos forecasts, other scoring) are in `chronos/results/` and `chronos/notebooks/chronos_results.ipynb`; they are not used here.

### 7.2 Model Size and Training Tokens
Three base GPTs were trained with the same data (1,029,321 training tokens, ≤ 2010), vocabulary (256) and context (512 days). The main model is chosen on validation loss (2011–2015), fixed before any test score; all three are reported as a size comparison. Fine-tuned Chronos is listed for comparison.

| Model | Parameters | Blocks × width | Validation loss | Steps to kept model | Tokens seen (kept model) | Training time (A100) | Test CRPS (bp) |
|---|---|---|---|---|---|---|---|
| GPT 99K | 0.1M | 1 × 64 | 3.6974 | 3,000 | 98.3M | 93 s | 80.85 |
| **GPT 3.36M (main)** | 3.4M | **4 × 256** | **3.6847** | 1,500 | 49.2M | 177 s | 80.82 |
| GPT 10.9M | 10.9M | 6 × 384 | 3.6865 | 1,000 | 32.8M | 253 s | 80.53 |
| Fine-tuned Chronos mini | 20M | 4 + 4 × 384 (encoder + decoder) | 5.7546* | 4,000 | 66.7M (+ pretraining) | ≈ 460 s per learning rate | 80.50 |

Tokens seen = steps × batch × tokens per window: GPT 64 × 512 per step; Chronos 32 × (512 context + 9 label tokens) per step, on 507,101 training tokens (1970–2010). Training time is the whole run: each GPT run trains 50% past its kept step to draw its loss curve; each Chronos run is 5,000 steps. *Chronos's validation loss is cross-entropy over its own 4,096-token vocabulary, so it is not comparable with the GPT's. The random walk and GARCH are not trained on tokens: each forecast uses the past 252 returns, each monthly GARCH fit the past 2,520.

- **Main model: 3.36M**, the lowest validation loss; it is also the smaller of the two near-tied sizes.
- The scaling-law fit on ≤ 2010 data points to about 12K parameters, but validation loss keeps falling up to 3.36M, and on the test period the largest model is best: with fixed data seen many times, the fit's best size does not carry over (`rw_garch_gpt_pipeline/BLUEPRINT.md`).
- Validation loss is token cross-entropy, not CRPS, and the 3.36M / 10.9M gap on it is 0.002; it could not separate the two sizes.

Sections 7.3–7.7 come from [`final_results.ipynb`](final_results.ipynb) (also `evaluation/results_analysis.ipynb`), which scores every forecast table with the shared rules.

### 7.3 Industry-Level Performance

CRPS per industry over the test period, each model against GARCH(1,1) rolling (49 industries; "significantly" = per-industry DM test at 5%):

| Model | Better than GARCH(1,1) | Significantly better | Significantly worse | Best of all 9 models |
|---|---|---|---|---|
| Fine-tuned Chronos | 30 | 9 | 0 | 19 |
| GPT 10.9M | 30 | 4 | 4 | 18 |
| GARCH(1,1) rolling (benchmark) | – | – | – | 7 |
| GARCH(p,q) rolling | 27 | 0 | 0 | 5 |
| GPT 99K | 8 | 0 | 16 | 0 |
| GPT 3.36M (main) | 7 | 0 | 6 | 0 |
| Zero-shot Chronos mini | 0 | 0 | 47 | 0 |
| Zero-shot Chronos tiny | 0 | 0 | 49 | 0 |
| Random walk | 0 | 0 | 49 | 0 |

- The last column adds up to 49: in each industry exactly one model has the lowest CRPS. Fine-tuned Chronos and GPT 10.9M take 37 of them; the 0s mean the model is never the single best, not missing data (the main GPT is usually just behind GPT 10.9M or fine-tuned Chronos).
- Fine-tuned Chronos is never significantly worse than GARCH(1,1) in any industry; on QLIKE it is significantly better in 19 (39%).
- Zero-shot Chronos is worse than GARCH(1,1) in every industry. Every model beats the random walk in all 49 industries except zero-shot tiny, which loses in 4 (Coal, Mines, Steel, Toys).
- Figure (gain over GARCH by industry): `final_results.ipynb`, section 8.

### 7.4 Performance Across Volatility Regimes
Days are sorted into terciles of the market volatility over the previous 21 days, known before the day:

```math
v_t = \frac{1}{21}\sum_{k=1}^{21}\ \frac{1}{49}\sum_{j=1}^{49}\left\lvert r_{t-k,\,j}\right\rvert .
```

| CRPS (bp) | Calm | Normal | Turbulent | 2020 |
|---|---|---|---|---|
| Random walk | 59.13 | 76.91 | 111.88 | 143.1 |
| GARCH(1,1) rolling | 58.17 | 75.15 | 108.50 | 132.3 |
| Zero-shot Chronos | 58.63 | 75.78 | 110.32 | 136.8 |
| Fine-tuned Chronos | **58.07** | **75.02** | 108.42 | 132.7 |
| GPT 3.36M (main) | 58.18 | 75.29 | 109.01 | 132.8 |
| GPT 10.9M | 58.32 | 75.11 | **108.18** | **131.5** |

- The gain over the random walk grows with volatility for every model (0.5–1 bp in calm periods, 1–4 bp in turbulent ones); 2020 carries the largest gains (143.1 → about 132 bp).
- Against GARCH(1,1), fine-tuned Chronos is slightly better in all three regimes (0.1 bp) but not in 2020, where GARCH is ahead by 0.4 bp. Zero-shot Chronos falls furthest behind GARCH in turbulent periods (+1.8 bp).

### 7.5 Volatility Forecasting Through 2020

| | Random walk | GARCH(1,1) | Zero-shot Chronos | Fine-tuned Chronos | GPT 3.36M |
|---|---|---|---|---|---|
| corr($\hat\sigma$, \|r\|) | 0.31 | 0.47 | 0.44 | 0.48 | 0.48 |
| mean $\hat\sigma$ ÷ mean \|r\|·√(π/2) | 1.09 | 1.04 | 1.05 | **1.01** | 1.06 |

- Every model's $\hat\sigma$ follows realized volatility; the random walk's 252-day window is the slowest and stays high through the rest of 2020.
- Fine-tuned Chronos gets the level right on average (for a normal return, $\mathbb{E}|r| = \sigma\sqrt{2/\pi}$); GARCH and the GPT are 4–6% too high.
- In March 2020 the language models react within days; GARCH's bands are wider and stay wide longer (fan charts for Banks, `final_results.ipynb` section 9).
- Figure: `final_results.ipynb` section 9.

### 7.6 Directional Predictability
Returns are almost uncorrelated from one day to the next, while their size is strongly persistent:

| Mean autocorrelation over 49 industries | r, lag 1 | r, lag 5 | \|r\|, lag 1 | \|r\|, lag 5 |
|---|---|---|---|---|
| Train ≤2010 | 0.038 | 0.006 | 0.317 | 0.266 |
| Test 2016+ | −0.052 | 0.025 | 0.266 | 0.230 |

- The sign of the lag-1 autocorrelation even flips between periods, so there is no stable pattern in direction to learn.
- 52.95% of test returns are positive, so always saying "up" is right 52.95% of the time. No model beats this: GARCH 52.9% (its mean is almost always positive), fine-tuned Chronos 52.3%, zero-shot 51.0%, GPT 3.36M 49.7%.
- The same models that fail on direction gain on volatility (7.5), as the project expected.

### 7.7 Statistical Significance
Diebold–Mariano against **GARCH(1,1) with monthly rolling refit** (pooled over industries; DM < 0 = model better):

| Model | CRPS: DM (p) | QLIKE: DM (p) |
|---|---|---|
| Random walk | +5.39 (< 0.001) | +2.82 (0.005) |
| GARCH(p,q) | −0.55 (0.58) | −0.79 (0.43) |
| Zero-shot Chronos mini | +4.61 (< 0.001) | +2.52 (0.012) |
| Zero-shot Chronos tiny | +5.61 (< 0.001) | +3.37 (< 0.001) |
| **Fine-tuned Chronos** | **−1.25 (0.21)** | **−3.38 (< 0.001)** |
| GPT 3.36M (main) | +1.45 (0.15) | −5.32 (< 0.001) |
| GPT 99K | +2.69 (0.007) | −3.77 (< 0.001) |
| GPT 10.9M | −0.73 (0.47) | −4.91 (< 0.001) |

Other comparisons: fine-tuned vs zero-shot Chronos −5.97 on CRPS and −3.36 on QLIKE (both p < 0.001); tiny vs mini +4.63 on CRPS (p < 0.001); GPT 3.36M vs fine-tuned Chronos +1.63 on CRPS (p = 0.10). All tests: `evaluation/results/test_final_dm.csv`.

## 8. Discussion

- **Where Chronos matches GARCH.** Fine-tuned on 1970–2010 returns, Chronos has the lowest CRPS of all models (80.50 against 80.60 bp for GARCH(1,1) refit monthly). The CRPS gap is not significant (DM −1.25, p = 0.21), but its volatility forecasts are significantly better (QLIKE 1.576 against 1.590, DM −3.38). It is better than GARCH in 30 of 49 industries and in every volatility regime, never significantly worse in any industry, and has the most accurate average volatility level.
- **Where it loses.** Zero-shot Chronos is significantly worse than GARCH(1,1) on both CRPS and QLIKE (DM +4.61 and +2.52), worst in turbulent periods: without training on returns, a general time-series model does not reach the classical benchmark. Even fine-tuned, Chronos is behind GARCH in 2020 (132.7 against 132.3 bp), its 90% intervals are slightly narrow (88.8% coverage), and its residuals keep more volatility clustering than GARCH's (24% of industries against 6%).
- **The GPT from scratch.** A 3.36M-parameter GPT trained only on ≤ 2010 returns matches GARCH on CRPS (no significant difference) and beats it on QLIKE (DM −5.32). Its intervals are the best calibrated in coverage (90.2% / 95.1%), but its quantiles are shifted low (more returns fall above the median than below).
- **Why direction is not predictable.** Day-to-day returns carry almost no autocorrelation, and its sign changes between periods (7.6); the volatility of returns is persistent. Every model improves on the random walk through σ, not through the mean, and no model beats always saying "up".
- **What training adds.** Fine-tuning gives about 1 bp of CRPS (1.3%) over zero-shot, significant (DM −5.97); model size helps too (mini beats tiny; GPT 10.9M beats 3.36M on test). GARCH(p,q) adds nothing over GARCH(1,1): one lagged variance is enough.
- **Limits.** Each industry is forecast from its own past only; one extreme episode (2020) carries much of the gain over the random walk; the differences among the best models (GARCH, fine-tuned Chronos, GPT) are a fraction of a basis point; only value-weighted portfolios are scored.
- **Avoiding bias.** Learning rate, checkpoint, GPT size and GARCH order were chosen on training or validation data (≤ 2015); the test period was scored once per final model, and the main models were not changed after seeing test scores.

## 9. Conclusion and Future Work

A language model can match GARCH for one-day-ahead return distributions, but only after training on returns: zero-shot Chronos loses to GARCH(1,1), fine-tuned Chronos is level with it on CRPS and better on volatility (QLIKE), and a small GPT trained from scratch does the same. No model predicts direction. Next steps: cross-industry context (forecast each industry with the others as covariates), multi-day horizons, and equal-weighted portfolios as a robustness check.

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
# 2. GARCH orders by BIC on <= 2010: rw_garch_gpt_pipeline/notebooks/1_data (or use from_gpu/final/outputs/1_data/garch_orders.csv)
python baselines/garch_rolling.py                                  # 3. GARCH(1,1)-t, monthly rolling refit (CPU)
python baselines/garch_rolling.py --orders bic                     #    GARCH(p,q)-t
bash chronos/run_jetstream2_train.sh                               # 4. Chronos (GPU)
# 5. GPT (GPU): rw_garch_gpt_pipeline/notebooks/2_step_sizes, 3_scaling_laws, 4b, 5b_train_bases, 6b_base_models
python evaluation/score_tables.py rw_garch_gpt_pipeline/outputs/forecasts/test/*.parquet \
    chronos/results/forecasts/chronos_{mini,tiny}_public_value_test.parquet \
    chronos/results/forecasts/chronos_ft_jetstream2_value_test.parquet --out evaluation/results/test_final.csv   # 6. scores
jupyter nbconvert --to notebook --execute --inplace final_results.ipynb   # 7. every result and figure
```
Before leaving, check `tmux ls` and `nvidia-smi` for teammates' runs, then turn the machine off at the portal (1 hour = 16 credits).

## 11. Repository Structure

```text
gpt-against-garch/
├── README.md
├── final_results.ipynb        # all results in one notebook, from data to answers
├── requirements.txt           # one pinned environment (install torch first)
├── data/                      # preprocess.py, data_utils.py (loader and split); raw/, processed/ not in git
├── baselines/                 # random_walk.py, garch_rolling.py (GARCH(1,1) and GARCH(p,q), monthly refit)
├── chronos/                   # Chronos (run commands from this folder)
│   ├── run_jetstream2_train.sh  # full Chronos pipeline on the class GPU (train, select, forecast, score)
│   ├── src/                   # chronos_exact.py (final forecasts), prepare_finetune_data.py,
│   │                          # validation_loss.py, chronos_zero_shot.py and score_forecasts.py (sampled)
│   ├── configs/               # fine-tuning configs
│   ├── notebooks/             # pipeline steps and results
│   └── results/               # result tables; forecasts/, checkpoints/, chronos-forecasting/ not in git
├── rw_garch_gpt_pipeline/     # random walk, rolling GARCH, GPT from scratch, evaluation code
│   ├── src/  notebooks/       # notebooks run in order (below)
│   ├── from_gpu/final/        # class-GPU results: outputs and executed notebooks
│   ├── config.yaml            # settings; src/, notebooks/, config.yaml and outputs/ must stay together
│   ├── BLUEPRINT.md  report/  # GPT design notes, progress report
│   └── requirements.txt       # points to the root requirements.txt
├── evaluation/                # score_tables.py (score any forecast tables), results/, results_analysis.ipynb
├── guides_and_architecture/   # architecture map, chronos_guide.md
└── archive/                   # earlier versions (P4v3, P4v4), old files
```

| Notebook (`rw_garch_gpt_pipeline/notebooks/`) | Covers |
|---|---|
| `0_setup` | Install packages, download public Chronos |
| `1_data` | Time split, volatility clustering, GARCH(p,q) orders by BIC, GPT tokenizer |
| `1e`, `1f`, `1g` | GARCH(1,1)-t and GARCH(p,q)-t refit monthly on a rolling window; GARCH(1,q) monthly search |
| `2_step_sizes` … `5b_train_bases` | GPT: learning rate, scaling laws, architectures, base training (three sizes) |
| `6b_base_models` | GPT forecasts; public Chronos tiny / mini |
| `8_final` | GARCH and GPT models: scores, DM tests, σ vs \|r\| plot |
| `demo` | Trained 3.36M GPT against GARCH(1,1) for one industry and day (CPU) |

## 12. Use of AI Tools

We used an AI assistant (Claude, Anthropic) during this project, in line with the course policy:

- **Code:** help writing and debugging scripts (for example the exact-quantile forecasts, the scoring script, the Jetstream2 run scripts and the figure scripts).
- **Writing:** drafting and editing parts of this README, the notebook text and the architecture map.
- **Running and checking:** running scoring, plotting and notebook steps on our machines, and checking that results files, tables and the text agree.

We made the decisions on the research design, the models and their settings, and we reviewed the AI-assisted code, runs and text. All numbers in this repository come from code in this repository run on our data, and we are responsible for all of it.

## 13. References

**Data**
- French, K. R. *Data Library: 49 Industry Portfolios (daily)*. Tuck School of Business, Dartmouth. https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html

**Volatility models**
- Engle, R. F. (1982). Autoregressive conditional heteroscedasticity with estimates of the variance of United Kingdom inflation. *Econometrica*, 50(4), 987–1007.
- Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. *Journal of Econometrics*, 31(3), 307–327.
- Bollerslev, T. (1987). A conditionally heteroskedastic time series model for speculative prices and rates of return. *Review of Economics and Statistics*, 69(3), 542–547. (GARCH with Student-t errors)
- Hansen, P. R., & Lunde, A. (2005). A forecast comparison of volatility models: does anything beat a GARCH(1,1)? *Journal of Applied Econometrics*, 20(7), 873–889.

**Language models**
- Noguer i Alonso, M., & Pereira Franklin, R. (2026). Pretrained time-series foundation models for financial return forecasting. arXiv:2606.27100. (Benchmarks Chronos, TimesFM, Moirai and others on five large U.S. stocks against a random walk; the related study named in the project brief.)
- Ansari, A. F., et al. (2024). Chronos: Learning the language of time series. *Transactions on Machine Learning Research*. arXiv:2403.07815. Code: https://github.com/amazon-science/chronos-forecasting
- Raffel, C., et al. (2020). Exploring the limits of transfer learning with a unified text-to-text transformer. *Journal of Machine Learning Research*, 21(140), 1–67. (T5, the Chronos backbone)
- Vaswani, A., et al. (2017). Attention is all you need. *Advances in Neural Information Processing Systems*, 30.
- Hoffmann, J., et al. (2022). Training compute-optimal large language models. *Advances in Neural Information Processing Systems*, 35. arXiv:2203.15556. (scaling-law fit for the GPT)

**Evaluation**
- Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *Journal of the American Statistical Association*, 102(477), 359–378. (CRPS)
- Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics*, 160(1), 246–256. (QLIKE)
- Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263.
- Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703–708.
- Ljung, G. M., & Box, G. E. P. (1978). On a measure of lack of fit in time series models. *Biometrika*, 65(2), 297–303.

**Software**
- Sheppard, K. *arch: ARCH models in Python* (version 8.0.0). https://github.com/bashtage/arch

