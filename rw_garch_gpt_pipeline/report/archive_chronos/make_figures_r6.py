"""Report figures after round 6 (rolling GARCHs; fit-once GARCHs removed; 3.36M is the main GPT). Run from P4v4/:
python report/make_figures_r6.py
Inputs: from_gpu/round1 (steps 1-3), round2_3 (5b), round4 (1e fits), round6 (1g, 8_final, diagnostics).
Output: report/figures_r6/*.png (report/figures/ is left as it was)."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R1, R23 = Path("from_gpu/round1/outputs"), Path("from_gpu/round2_3/outputs")
R4, R6 = Path("from_gpu/round4/outputs"), Path("from_gpu/round6/outputs")
DG, OUT = Path("from_gpu/round6/diagnostics"), Path("report/figures_r6")
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "axes.edgecolor": "#444444", "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "lines.linewidth": 1.4, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight", "figure.dpi": 100})

# one colour per model, the same in every figure (validated: blue / orange / aqua)
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#7a7a7a"
GPT_RAMP = {"gpt_base_99K": "#9cc3f0", "gpt_base_3.36M": "#4f95e6", "gpt_base_10.9M": "#1a4f99"}
REF = "garch11_rolling"                                                  # the brief's benchmark
COLOR = {**GPT_RAMP, REF: ORANGE, "garch_rolling": "#f8a77d", "chronos_mini_public": AQUA,
         "chronos_tiny_public": "#7fdcc9", "rw": GREY}
LABEL = {"gpt_base_99K": "GPT 99K", "gpt_base_3.36M": "GPT 3.36M (main)", "gpt_base_10.9M": "GPT 10.9M",
         REF: "GARCH(1,1)", "garch_rolling": "GARCH(p,q)", "chronos_mini_public": "Chronos mini",
         "chronos_tiny_public": "Chronos tiny", "rw": "Random walk"}
ORDER = ["gpt_base_3.36M", "gpt_base_10.9M", "gpt_base_99K", "garch_rolling", "chronos_mini_public",
         "chronos_tiny_public", "rw"]
size_label = lambda n: f"{n / 1e6:.3g}M" if n >= 1e6 else f"{n / 1e3:.0f}K"


def save(fig, name):
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)
    print("wrote", name)


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


# Fig 1: volatility clustering in the training data
acf = pd.read_csv(R1 / "1_data/acf.csv", index_col="lag")
fig, ax = plt.subplots(figsize=(6.3, 2.6))
for col, c, lab in [("r^2", ORANGE, r"$r^2$"), ("|r|", BLUE, r"$|r|$"), ("r", GREY, r"$r$")]:
    ax.plot(acf.index, acf[col], color=c, label=lab)
    ax.annotate(lab, (acf.index[-1], acf[col].iloc[-1]), xytext=(4, 0), textcoords="offset points",
                va="center", fontsize=8)
ax.axhline(0, color="#444444", lw=0.6)
ax.set(xlabel="lag (trading days)", ylabel="mean autocorrelation", xlim=(0, 53))
ax.set_title("Autocorrelation of daily returns, mean over 49 industries, 1926–2010", loc="left")
save(fig, "fig01_acf.png")

# Fig 2: (a) step sizes, (b) vocabulary
sw = pd.read_csv(R1 / "2_step_sizes/sweep.csv")
vb = pd.read_csv(R1 / "3_scaling_laws/vocab.csv")
fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.6), gridspec_kw={"width_ratios": [1.6, 1], "wspace": 0.4})
for (n, g), c in zip(sw.groupby("N"), [BLUE, ORANGE]):
    g = g.sort_values("peak")
    a.plot(g["peak"], g["lowest_val"], "-o", color=c, ms=4, label=f"{size_label(n)} parameters")
    best = g.loc[g["lowest_val"].idxmin()]
    a.plot(best["peak"], best["lowest_val"], "o", ms=9, mfc="none", mec=c, mew=1.2)
a.set(xscale="log", xlabel="peak learning rate", ylabel="lowest validation loss (nats/token)")
a.set_title("(a) Step 2: peak learning rate (V = 1024)", loc="left")
a.legend(loc="upper center")
b.plot(vb["V"], vb["val_nll"], "-o", color=BLUE, ms=4)
b.plot(vb["V"].iloc[0], vb["val_nll"].iloc[0], "o", ms=9, mfc="none", mec=BLUE, mew=1.2)
b.set(xscale="log", xticks=vb["V"], xticklabels=vb["V"], xlabel="vocabulary size V",
      ylabel="error per return (nats)")
b.minorticks_off()
b.set_title("(b) Step 3a: vocabulary", loc="left")
save(fig, "fig02_steps_vocab.png")

# Fig 3: scaling grid and fit
grid = pd.read_csv(R1 / "3_scaling_laws/grid.csv")
sc = json.loads((R1 / "choices.json").read_text())["scaling"]
c = sc["constants"]
L = lambda N, D: c["E"] + c["A"] / N ** c["alpha"] + c["B"] / D ** c["beta"]
Ds, Ns = sorted(grid["D"].unique()), sorted(grid["N"].unique())
blues = ["#bcd6f5", "#84b4ec", "#3f87de", "#1a4f99"]
fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.9), sharey=True)
Nline = np.logspace(np.log10(Ns[0] / 3), np.log10(Ns[-1] * 2), 200)
for D, col in zip(Ds, blues):
    g = grid[grid["D"] == D].sort_values("N")
    a.plot(Nline, L(Nline, D), color=col, lw=1.1)
    a.plot(g["N"], g["val_loss"], "o", color=col, ms=4, mec="white", mew=0.5, label=f"D = {D / 1e3:,.0f}K")
a.axvline(sc["best_size"], color="#444444", ls="--", lw=0.8)
a.annotate("fit's best\nsize 12K", (sc["best_size"], 3.721), xytext=(4, 0), textcoords="offset points", fontsize=7.5)
a.set(xscale="log", xlabel="parameters N", ylabel="validation loss (nats/token)")
a.set_title("(a) Loss against model size", loc="left")
a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, title="training tokens D", title_fontsize=7.5)
reds = ["#fcd9c5", "#f9b38c", "#f47230", "#c94f12", "#7d2e06"]
Dline = np.logspace(np.log10(Ds[0] / 1.5), np.log10(Ds[-1] * 1.5), 200)
for N, col in zip(Ns, reds):
    g = grid[grid["N"] == N].sort_values("D")
    b.plot(Dline, L(N, Dline), color=col, lw=1.1)
    b.plot(g["D"], g["val_loss"], "o", color=col, ms=4, mec="white", mew=0.5, label=size_label(N))
b.set(xscale="log", xlabel="training tokens D")
b.set_title("(b) Loss against data", loc="left")
b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, title="model size N", title_fontsize=7.5)
save(fig, "fig03_scaling.png")

# Fig 4: training curves of the three base models
summ = pd.read_csv(R23 / "5b_train_base/summary.csv", index_col=0)
fig, axs = plt.subplots(1, 3, figsize=(6.3, 2.5), sharey=True)
for ax, name in zip(axs, ["99K", "3.36M", "10.9M"]):
    lo = pd.read_csv(R23 / f"5b_train_base/base_{name}/losses.csv")
    col = GPT_RAMP[f"gpt_base_{name}"] if name != "99K" else "#4f95e6"
    ax.plot(lo["step"], lo["training_loss"], color=GREY, lw=1.1, label="training")
    ax.plot(lo["step"], lo["validation_loss"], color=BLUE, label="validation")
    s = summ.loc[name]
    kept = lo.loc[lo["step"] == s["best_step"], "validation_loss"].iloc[0]
    ax.plot(s["best_step"], kept, "o", ms=7, mfc="white", mec="#111111", mew=1.1, zorder=5)
    if pd.notna(s["gap_step"]):
        ax.axvspan(s["gap_step"], lo["step"].max(), color="#f2f2f2", zorder=0, lw=0)
    ax.set_title(f"{name}: kept step {int(s['best_step']):,}", loc="left", fontsize=8.5)
    ax.set(xlabel="training step", ylim=(2.5, 5.0))
axs[0].set_ylabel("cross-entropy (nats/token)")
axs[0].legend(loc="lower left")
save(fig, "fig04_base_training.png")

# Fig 5: the rolling GARCHs: (a) q chosen by BIC each month vs on 1926-2010, (b) GARCH(1,1) persistence over time
q_month = pd.concat([pd.read_csv(R6 / "1g_garch_q_rolling/val_fits_garch_q_rolling.csv"),
                     pd.read_csv(R6 / "1g_garch_q_rolling/test_fits.csv")], ignore_index=True)["q"].value_counts()
q_once = pd.read_csv(R6.parent.parent / "round5/outputs/1_data/garch_orders.csv")["q"].value_counts()
qs = range(1, 8)
fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.6), gridspec_kw={"wspace": 0.4})
w = 0.38
a.bar(np.array(qs) - w / 2, [100 * q_once.get(q, 0) / q_once.sum() for q in qs], w, color="#f8a77d", label="on 1926–2010")
a.bar(np.array(qs) + w / 2, [100 * q_month.get(q, 0) / q_month.sum() for q in qs], w, color=ORANGE,
      label="on each 10-year window")
a.set(xticks=list(qs), xlabel="q (GARCH lags), p = 1", ylabel="% of industries / industry-months")
a.set_title("(a) Order chosen by BIC", loc="left")
a.legend(loc="upper right", title="BIC", title_fontsize=7.5, handlelength=1.2, bbox_to_anchor=(1.06, 1.0))
f11 = pd.read_csv(R4 / "1e_garch11_rolling/fits.csv", parse_dates=["month"])
f11["persistence"] = f11["alpha[1]"] + f11["beta[1]"]
med = f11.groupby("month")[["persistence"]].median()
lo_, hi_ = f11.groupby("month")["persistence"].quantile(0.1), f11.groupby("month")["persistence"].quantile(0.9)
b.fill_between(med.index, lo_, hi_, color="#fcd9c5", lw=0)
b.plot(med.index, med["persistence"], color=ORANGE)
b.set(ylabel="persistence (alpha + beta)", ylim=(0.9, 1.0))
b.set_title("(b) Rolling GARCH(1,1) persistence (median, 10–90%)", loc="left")
save(fig, "fig05_rolling_garch.png")

# Fig 6: test scores relative to GARCH(p,q), with Diebold-Mariano stars
sc6 = pd.read_csv(R6 / "8_final/test_scores.csv", index_col=0)
dm6 = pd.read_csv(R6 / "8_final/test_dm_tests.csv")
dm6 = dm6[dm6["vs"] == REF].set_index(["model", "metric"])
fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.9), sharey=True)
ypos = np.arange(len(ORDER))[::-1]
for ax, k in zip(axs, ["CRPS", "QLIKE"]):
    rel = 100 * (sc6.loc[ORDER, k] / sc6.loc[REF, k] - 1)
    ax.axvline(0, color="#444444", lw=0.8)
    for y0, m in zip(ypos, ORDER):
        ax.plot([0, rel[m]], [y0, y0], color="#d0d0d0", lw=1, zorder=1)
        ax.plot(rel[m], y0, "o", ms=6.5, color=COLOR[m], mec="white", mew=0.6, zorder=3)
        st = stars(dm6.loc[(m, k), "p_value"])
        ax.annotate(f"{rel[m]:+.2f}%{st}", (rel[m], y0), xytext=(6 if rel[m] >= 0 else -6, 0),
                    textcoords="offset points", ha="left" if rel[m] >= 0 else "right", va="center", fontsize=7.5)
    span = max(abs(rel.min()), abs(rel.max())) * 1.45
    ax.set_xlim(-span if rel.min() < 0 else -span * 0.25, span)
    ax.set_xlabel("% difference from rolling GARCH(1,1)")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"({'a' if k == 'CRPS' else 'b'}) {k}", loc="left")
axs[0].set_yticks(ypos, [LABEL[m] for m in ORDER])
save(fig, "fig06_test_scores.png")

# Fig 7: interval coverage
models7 = ORDER[:3] + [REF, "garch_rolling", "chronos_mini_public", "chronos_tiny_public", "rw"]
fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.9), sharey=True)
yp = np.arange(len(models7))[::-1]
for ax, k, nom in zip(axs, ["Cov90", "Cov95"], [0.90, 0.95]):
    ax.axvline(nom, color="#444444", lw=0.8, ls="--")
    for y0, m in zip(yp, models7):
        ax.plot(sc6.loc[m, k], y0, "o", ms=6.5, color=COLOR[m], mec="white", mew=0.6)
        ax.annotate(f"{sc6.loc[m, k]:.3f}", (sc6.loc[m, k], y0), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=7.5)
    ax.set_xlim(nom - 0.02, nom + 0.025)
    ax.set_xlabel("share of returns inside the interval")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"({'a' if k == 'Cov90' else 'b'}) {int(nom * 100)}% interval", loc="left")
axs[0].set_yticks(yp, [LABEL[m] for m in models7])
save(fig, "fig07_coverage.png")

# Fig 8: calibration: (a) reliability, (b) PIT histograms
rel = pd.read_csv(DG / "reliability.csv", index_col="level")
pit = pd.read_csv(DG / "pit_counts.csv", index_col="k")
show = [REF, "gpt_base_3.36M", "chronos_mini_public", "rw"]
cl = {REF: ORANGE, "gpt_base_3.36M": BLUE, "chronos_mini_public": AQUA, "rw": GREY}
fig = plt.figure(figsize=(6.3, 3.3))
gs = fig.add_gridspec(2, 4, width_ratios=[2.2, 1, 1, 0.02], hspace=0.65, wspace=0.35)
a = fig.add_subplot(gs[:, 0])
a.axhline(0, color="#444444", lw=0.8)
for m in show:
    a.plot(rel.index, 100 * (rel[m] - rel.index), color=cl[m], label=LABEL[m])
a.set(xlabel=r"quantile level $\tau$", ylabel=r"observed share below $q_\tau$ − $\tau$ (pp)")
a.set_title("(a) Quantile reliability", loc="left")
a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
for i, m in enumerate(show):
    ax = fig.add_subplot(gs[i // 2, 1 + i % 2])
    cnt = pit[m].to_numpy()
    k20 = np.add.reduceat(cnt, np.arange(0, len(cnt), 5))          # 20 bins of 5 quantile steps (0.05)
    dens = k20 / k20.sum() * len(k20)
    ax.bar(np.arange(len(k20)) / len(k20), dens, width=1 / len(k20), align="edge", color=cl[m],
           edgecolor="white", lw=0.5)
    ax.axhline(1, color="#444444", lw=0.7, ls="--")
    ax.set(xlim=(0, 1), ylim=(0, 1.6), xticks=[0, 0.5, 1], yticks=[0, 1])
    ax.set_title(("(b) PIT: " if i == 0 else "") + LABEL[m].replace(" (main)", ""), fontsize=8, loc="left")
    ax.grid(False)
save(fig, "fig08_calibration.png")

# Fig 9: per-industry Diebold-Mariano against GARCH(p,q)
dmi = pd.read_csv(DG / "dm_per_industry.csv")
gpts = ["gpt_base_3.36M", "gpt_base_99K", "gpt_base_10.9M"]
rng = np.random.default_rng(0)
ylo = dmi[dmi["model"].isin(gpts)]["stat"].min() - 1.8
yhi = dmi[dmi["model"].isin(gpts)]["stat"].max() + 0.5
fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.8), sharey=True)
for ax, k in zip(axs, ["CRPS", "QLIKE"]):
    ax.set_ylim(ylo, yhi)
    ax.axhspan(-1.96, 1.96, color="#f2f2f2", lw=0, zorder=0)
    ax.axhline(0, color="#444444", lw=0.6)
    for i, m in enumerate(gpts):
        s = dmi[(dmi["model"] == m) & (dmi["metric"] == k)]["stat"].dropna()
        x = i + rng.uniform(-0.18, 0.18, len(s))
        ax.scatter(x, s, s=11, color=COLOR[m], edgecolor="white", lw=0.3, zorder=3)
        ax.plot([i - 0.28, i + 0.28], [s.median()] * 2, color="#111111", lw=1.3, zorder=4)
        ax.annotate(f"{(s < -1.96).sum()} better\n{(s > 1.96).sum()} worse", (i, ylo),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=6.8, color="#444444")
    ax.set_xticks(range(3), [LABEL[m].replace(" (main)", "\n(main)") for m in gpts])
    ax.grid(axis="x", visible=False)
    ax.set_title(f"({'a' if k == 'CRPS' else 'b'}) {k}", loc="left")
axs[0].set_ylabel("DM statistic vs rolling GARCH(1,1)")
save(fig, "fig09_dm_industries.png")

# Fig 10: rolling one-year loss difference against GARCH(p,q)
daily = pd.read_csv(DG / "daily_losses.csv", index_col=0, parse_dates=True)
roll = ["gpt_base_3.36M", "gpt_base_10.9M", "chronos_mini_public"]
rc = {"gpt_base_3.36M": BLUE, "gpt_base_10.9M": "#1a4f99", "chronos_mini_public": AQUA}
fig, axs = plt.subplots(2, 1, figsize=(6.3, 4.0), sharex=True)
for ax, k in zip(axs, ["CRPS", "QLIKE"]):
    ax.axhline(0, color="#444444", lw=0.8)
    ax.axvspan(pd.Timestamp("2020-02-20"), pd.Timestamp("2020-06-30"), color="#f2f2f2", lw=0, zorder=0)
    for m in roll:
        d = (daily[f"{m}|{k}"] - daily[f"{REF}|{k}"]).rolling(252, min_periods=200).mean()
        ax.plot(d.index, d, color=rc[m], lw=1.2, label=LABEL[m])
    ax.set_ylabel(f"{k} − GARCH(1,1)")
    ax.set_title(f"({'a' if k == 'CRPS' else 'b'}) {k}: 252-day rolling mean of the daily difference", loc="left")
axs[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)
save(fig, "fig10_rolling.png")

# Fig 11: predicted sigma against realised |r|
ds = pd.read_csv(DG / "daily_sigma.csv", index_col=0, parse_dates=True).loc[:"2020-12-31"]
fig, ax = plt.subplots(figsize=(6.3, 2.8))
ax.plot(ds.index, ds["abs_r"] * np.sqrt(np.pi / 2), color="#c8c8c8", lw=0.6,
        label=r"realised $|r|\sqrt{\pi/2}$")
for m, col in [("rw", GREY), (REF, ORANGE), ("chronos_mini_public", AQUA), ("gpt_base_3.36M", BLUE)]:
    ax.plot(ds.index, ds[m], color=col, lw=1.1, label=LABEL[m])
ax.set(ylabel=r"predicted $\sigma$ (% per day)", ylim=(0, None))
ax.set_title(r"Predicted $\sigma$ against realised volatility, 2016–2020 (mean over 49 industries)", loc="left")
ax.legend(loc="upper left", ncol=2)
save(fig, "fig11_sigma.png")
