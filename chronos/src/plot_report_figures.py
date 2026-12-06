"""Two report figures for Chronos (Q8): fine-tuning loss curves and a fan chart of the fine-tuned model.

    python chronos/src/plot_report_figures.py        # from the repository root

Inputs: trainer_state.json of each learning rate (chronos/checkpoints_jetstream2/, from the class GPU),
chronos/results/loss_by_checkpoint_jetstream2.csv, the fine-tuned and GARCH(1,1) test forecast tables.
Outputs: chronos/results/figures/loss_curves.png, fan_chart_banks_2020.png, sigma_vs_absret_2020.png.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data"))
from data_utils import load_french49  # noqa: E402

CK = ROOT / "chronos/checkpoints_jetstream2"
OUT = ROOT / "chronos/results/figures"
OUT.mkdir(parents=True, exist_ok=True)
LRS = {"1e-5": "tab:orange", "3e-5": "tab:green", "1e-4": "tab:blue"}

# 1. Loss curves: training loss every 50 steps (log_history), validation loss every 1,000 steps
val = pd.read_csv(ROOT / "chronos/results/loss_by_checkpoint_jetstream2.csv", dtype={"lr": str})
zs = val[val["model"] == "zero-shot"].iloc[0]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for lr, col in LRS.items():
    hist = json.load(open(CK / f"lr{lr}/run-0/checkpoint-5000/trainer_state.json"))["log_history"]
    h = pd.DataFrame([r for r in hist if "loss" in r])
    ax[0].plot(h["step"], h["loss"], color=col, lw=1, label=f"lr {lr}")
    v = val[val["lr"] == lr].sort_values("step")
    ax[1].plot(v["step"], v["val_loss"], marker="o", color=col, label=f"lr {lr}")
ax[1].plot(4000, val.query("lr == '1e-4' and step == 4000")["val_loss"].iloc[0], marker="*", ms=16,
           color="black", ls="none", label="chosen (lr 1e-4, step 4000)")
ax[0].set(title="Training loss (1970–2010), every 50 steps", xlabel="step", ylabel="cross-entropy")
ax[1].set(title=f"Validation loss (2011–2015); zero-shot: {zs.val_loss:.2f}", xlabel="step")
for a in ax:
    a.grid(alpha=0.3)
    a.legend(fontsize=8)
fig.suptitle("Fine-tuning chronos-t5-mini on daily industry returns (class A100, batch 32, 5,000 steps)")
fig.tight_layout()
fig.savefig(OUT / "loss_curves.png", dpi=150)

# 2. Fan chart: fine-tuned Chronos for Banks, January–June 2020, with GARCH(1,1)'s 90% band for comparison
ind, a, b = "Banks", "2020-01-01", "2020-06-30"


def series(path):
    fc = pd.read_parquet(path)
    fc = fc.set_axis(fc.index.set_levels(fc.index.levels[0].astype("datetime64[ns]"), level=0))
    return fc.xs(ind, level="series").loc[a:b]


ft = series(ROOT / "chronos/results/forecasts/chronos_ft_jetstream2_value_test.parquet")
ga = series(ROOT / "rw_garch_gpt_pipeline/outputs/forecasts/test/garch11_rolling.parquet")
r = (load_french49("value")[ind] * 100).loc[ft.index]
out = (r < ft["q0.05"]) | (r > ft["q0.95"])
out_g = (r < ga["q0.05"]) | (r > ga["q0.95"])

fig, ax = plt.subplots(figsize=(11, 4.5))
ax.fill_between(ft.index, ft["q0.05"], ft["q0.95"], color="tab:blue", alpha=0.2, label="fine-tuned Chronos 5–95%")
ax.fill_between(ft.index, ft["q0.25"], ft["q0.75"], color="tab:blue", alpha=0.4, label="fine-tuned Chronos 25–75%")
ax.plot(ft.index, ft["q0.5"], color="tab:blue", lw=1, label="median")
ax.plot(ga.index, ga["q0.05"], color="black", ls="--", lw=0.9, label="GARCH(1,1) 5% / 95%")
ax.plot(ga.index, ga["q0.95"], color="black", ls="--", lw=0.9)
ax.scatter(r.index[~out], r[~out], s=10, color="black", zorder=3, label="realized return")
ax.scatter(r.index[out], r[out], s=18, color="tab:red", zorder=3, label="outside the 90% interval")
ax.set(ylabel="daily return (%)",
       title=f"{ind}, one-day-ahead forecasts, Jan–Jun 2020\nOutside the 90% interval: "
             f"fine-tuned Chronos {out.mean():.0%} of days, GARCH(1,1) {out_g.mean():.0%}")
ax.grid(alpha=0.3)
ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.08))
fig.tight_layout()
fig.savefig(OUT / "fan_chart_banks_2020.png", dpi=150)
print("saved", *(p.relative_to(ROOT) for p in sorted(OUT.glob("*.png"))))

# 3. Predicted sigma vs realized volatility through 2020 (industry average), the main models incl. fine-tuned Chronos
sys.path.insert(0, str(ROOT / "rw_garch_gpt_pipeline"))
from data_utils import TEST_START  # noqa: E402
from src import random_walk  # noqa: E402


def full(path):
    fc = pd.read_parquet(path)
    return fc.set_axis(fc.index.set_levels(fc.index.levels[0].astype("datetime64[ns]"), level=0))


ret = load_french49("value") * 100
T, C = ROOT / "rw_garch_gpt_pipeline/outputs/forecasts/test", ROOT / "chronos/results/forecasts"
models = {"random walk": random_walk.forecast(ret, {"random_walk": {"window": 252}}, TEST_START, None),
          "GARCH(1,1) rolling": full(T / "garch11_rolling.parquet"),
          "zero-shot Chronos": full(C / "chronos_mini_public_value_test.parquet"),
          "fine-tuned Chronos": full(C / "chronos_ft_jetstream2_value_test.parquet"),
          "GPT 3.36M": full(T / "gpt_base_3.36M.parquet")}
end = "2020-12-31"
real = (ret.loc[TEST_START:end].abs().mean(axis=1).rolling(21).mean() * (np.pi / 2) ** 0.5)
fig, ax = plt.subplots(figsize=(11, 4.5))
ax.plot(real, color="black", lw=1.8, label="realized |r| × √(π/2), 21-day mean")
for m, fc in models.items():
    ax.plot(fc["sigma"].groupby(level="date").mean().loc[:end], lw=1, label=f"{m} σ")
ax.set(ylabel="daily volatility (%)", title="Predicted σ vs realized volatility, 2016–2020 (average over 49 industries)")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "sigma_vs_absret_2020.png", dpi=150)
print("saved", (OUT / "sigma_vs_absret_2020.png").relative_to(ROOT))
