import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _save(fig, path):
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def training_curve(log_csv, summary, gap, reference, path):
    """The whole run: training and validation loss, the gap between them, and where the run was stopped."""
    log = pd.read_csv(log_csv).drop_duplicates("step", keep="last")
    base = log["training_loss"] if reference == "train" else log["validation_loss"]
    rel = (log["validation_loss"] - log["training_loss"]) / base
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.plot(log["step"], log["training_loss"], color="tab:blue", label="training")
    ax.plot(log["step"], log["validation_loss"], color="tab:orange", label="validation")
    if summary.get("gap_step"):
        ax.axvspan(summary["gap_step"], log["step"].max(), color="red", alpha=0.06,
                   label=f"after the {gap:.0%} gap: extra steps, shown for the plot")

    # the two points, each with dashed guides down to its step and across to its validation loss
    points = [(summary["lowest_step"], summary["lowest_val"], "green", "o", "lowest validation"),
              (summary["best_step"], summary["val_loss"], "red", "*",
               "selected (gap point)" if summary["selected"] == "gap" else "selected (lowest validation)")]
    x0, y0 = log["step"].min() - 0.03 * log["step"].max(), ax.get_ylim()[0]
    for step, value, color, marker, name in points:
        ax.plot([step, step], [y0, value], ls="--", lw=0.9, color=color)
        ax.plot([x0, step], [value, value], ls="--", lw=0.9, color=color)
        ax.plot(step, value, marker, ms=13 if marker == "*" else 9, color=color,
                mfc=color if marker == "*" else "none", mew=1.6, label=f"{name}: {value:.4f} at step {step:,}")
    ax.set_xlim(left=x0); ax.set_ylim(bottom=y0)
    ax.set(xlabel="step", ylabel="cross-entropy",
           title=f"N = {summary['N']:,}, peak {summary['peak']:.0e}: kept step {summary['best_step']:,} "
                 f"(validation {summary['val_loss']:.4f})")
    right = ax.twinx()
    right.plot(log["step"], 100 * rel, color="grey", lw=0.8, alpha=0.7)
    right.axhline(100 * gap, color="grey", ls=":", lw=0.8)
    right.set_ylabel(f"gap: (validation - training) / {reference}, %", color="grey")
    ax.legend(fontsize=7, loc="upper center")
    _save(fig, path)


def loss_curve(log_csv, path, title):
    log = pd.read_csv(log_csv)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(log["step"], log["train_loss"], label="train")
    ax.plot(log["step"], log["val_ce"], label="validation")
    ax.set(xlabel="step", ylabel="cross-entropy (nats/token)", title=title)
    ax.legend(); _save(fig, path)


def lr_sweep(df, picks, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    for N, g in df.groupby("N"):
        g = g.sort_values("lr")
        ax.plot(g["lr"], g["best_val_ce"], marker="o", label=f"N = {N:,}")
    for p in picks:
        ax.axvline(p["lr"], ls=":", color="grey")
    ax.set(xscale="log", xlabel="peak learning rate eta_max", ylabel="validation loss",
           title="Step 2: learning-rate sweep (short runs)")
    ax.legend(); _save(fig, path)


def vocab_compare(df, path):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(df["V"].astype(str), df["best_val_nll"])
    ax.set(xlabel="vocabulary V", ylabel="validation NLL (nats per return)", title="Vocabulary comparison")
    lo, hi = df["best_val_nll"].min(), df["best_val_nll"].max()
    ax.set_ylim(lo - 0.05 * (hi - lo + 1e-3) - 0.01, hi + 0.01)
    _save(fig, path)


def scaling_curves(grid, chin, D_full, n_rule, path):
    """Loss vs N per data amount D, with the fitted Chinchilla curves and the N = D/20 dot (as in the notes)."""
    from .scaling import chin_loss
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    Ns = np.logspace(np.log10(grid["N"].min() / 2), np.log10(grid["N"].max() * 2), 100)
    for (D, g), c in zip(grid.groupby("D_unique"), plt.cm.viridis(np.linspace(0, 0.9, grid["D_unique"].nunique()))):
        g = g.sort_values("N")
        ax.scatter(g["N"], g["best_val_ce"], color=c)
        ax.plot(Ns, chin_loss(chin, Ns, D), color=c, label=f"D = {D:,}")
    ax.scatter([n_rule], [chin_loss(chin, n_rule, D_full)], color="red", zorder=5, label="N = D/20 (full D)")
    ax.set(xscale="log", xlabel="model size N (learned numbers)", ylabel="validation loss",
           title="Step 3: scaling (points = runs, lines = Chinchilla fit)")
    ax.legend(fontsize=8); _save(fig, path)


def kaplan(N, L, k, path):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.scatter(N, L, label="runs (full data)")
    Ns = np.logspace(np.log10(min(N) / 2), np.log10(max(N) * 2), 100)
    ax.plot(Ns, (k["N_c"] / Ns) ** k["alpha_N"], label=f"(Nc/N)^{k['alpha_N']:.3f}")
    if "floor_E" in k:
        ax.plot(Ns, k["floor_E"] + (k["floor_N_c"] / Ns) ** k["floor_alpha"], ls="--", label="with floor E")
    ax.set(xscale="log", yscale="log", xlabel="N", ylabel="validation loss", title="Kaplan: L(N)")
    ax.legend(fontsize=8); _save(fig, path)


def vol_vs_abs_returns(y, fcs, series, end, path):
    pick = (lambda s: s.groupby(level="date").mean()) if series == "ALL" else (lambda s: s.xs(series, level="series"))
    absr = pick(y.abs()).loc[:end]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(absr.index, absr, color="0.75", lw=0.6, label="|r| realized")
    for m, fc in fcs.items():
        sig = pick(fc["sigma"]).loc[:end]
        ax.plot(sig.index, sig, lw=1.0, label=f"{m} sigma")
    ax.set(ylabel="% per day", title=f"Predicted volatility vs realized |r| ({series})")
    ax.legend(fontsize=8, ncol=3); _save(fig, path)


def acf_profile(acf_df, path, train_end):
    fig, ax = plt.subplots(figsize=(7, 4))
    for c in acf_df:
        ax.plot(acf_df.index, acf_df[c], marker=".", label=c)
    ax.axhline(0, color="k", lw=0.5)
    ax.set(xlabel="lag (days)", ylabel="mean ACF across industries", title=f"Volatility clustering (<= {train_end})")
    ax.legend(); _save(fig, path)
