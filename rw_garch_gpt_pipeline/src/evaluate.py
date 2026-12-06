"""Score saved forecasts on a common (date, industry) set: table, DM tests, residual clustering, sigma plot."""
import pandas as pd

from . import forecast_format, metrics, plots, stats_tests, vol_clustering
from .data import load_returns
from .utils import out_path


def run(cfg, split, step_dir, models=None, refs=("garch11_rolling", "rw")):
    """refs: the models every other model is tested against (Diebold-Mariano)."""
    ev = cfg["evaluation"]
    files = sorted(out_path(cfg, "forecasts", split, "x").parent.glob("*.parquet"))
    fcs = {p.stem: forecast_format.load(p) for p in files if models is None or p.stem in models}
    y_all = load_returns(cfg).stack().dropna().rename_axis(["date", "series"])

    idx = y_all.index
    for fc in fcs.values():
        idx = idx.intersection(fc.index)
    y = y_all.loc[idx]
    fcs = {m: fc.loc[idx] for m, fc in fcs.items()}
    print(f"{split}: {len(idx):,} forecasts, {idx.get_level_values(0).nunique()} days, models {list(fcs)}")

    loss = {m: metrics.losses(y, fc) for m, fc in fcs.items()}
    table = metrics.summary(loss)
    table["LB_z2_reject"] = {m: (vol_clustering.residual_clustering(y, fc) < 0.05).mean() for m, fc in fcs.items()}
    dm = pd.concat([stats_tests.dm_table(loss, metric, ref)
                    for ref in refs if ref in loss for metric in ("CRPS", "QLIKE")])

    table.to_csv(out_path(cfg, step_dir, f"{split}_scores.csv"))
    dm.to_csv(out_path(cfg, step_dir, f"{split}_dm_tests.csv"), index=False)
    plots.vol_vs_abs_returns(y, fcs, ev["plot_series"], ev["plot_end"], out_path(cfg, step_dir, f"{split}_vol_vs_absret.png"))

    pd.set_option("display.width", 200)
    print("\nScores (lower CRPS/QLIKE better; Cov90/95 target 0.90/0.95; LB_z2_reject = leftover clustering):")
    print(table.round(4))
    print("\nDiebold-Mariano (stat<0: model better than reference):")
    print(dm.round(4).to_string(index=False))
    return table, dm
