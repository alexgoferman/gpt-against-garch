"""Forecast diagnostics for the report figures (reads outputs/forecasts/test, writes diagnostics/ only).
Run from ~/neel-p4v4:  ~/neel-venv/bin/python diagnostics/diag_forecasts.py"""
import numpy as np
import pandas as pd

from src import forecast_format, metrics, stats_tests
from src.data import load_returns
from src.setup import config, out_path

OUT = "diagnostics"
cfg = config()
files = sorted(out_path(cfg, "forecasts", "test", "x").parent.glob("*.parquet"))
fcs = {p.stem: forecast_format.load(p) for p in files}
y_all = load_returns(cfg).stack().dropna().rename_axis(["date", "series"])
idx = y_all.index
for fc in fcs.values():
    idx = idx.intersection(fc.index)
y = y_all.loc[idx]
fcs = {m: fc.loc[idx] for m, fc in fcs.items()}
print(f"{len(idx):,} industry-days, models {list(fcs)}")

loss = {m: metrics.losses(y, fc) for m, fc in fcs.items()}

# 1. daily cross-industry mean losses (for rolling plots)
daily = pd.concat({m: l[["CRPS", "QLIKE"]].groupby(level="date").mean() for m, l in loss.items()}, axis=1)
daily.columns = [f"{m}|{k}" for m, k in daily.columns]
daily.to_csv(f"{OUT}/daily_losses.csv")

# 2. per-industry DM vs garch (CRPS, QLIKE) and mean losses
rows = []
for m in fcs:
    if m == "garch":
        continue
    for k in ("CRPS", "QLIKE"):
        d = loss[m][k] - loss["garch"][k]
        for s, ds in d.groupby(level="series"):
            stat, p = stats_tests.dm_test(ds.values)
            rows.append({"model": m, "metric": k, "series": s, "stat": stat, "p": p, "mean_diff": ds.mean()})
pd.DataFrame(rows).to_csv(f"{OUT}/dm_per_industry.csv", index=False)

# 3. reliability: share of returns below each forecast quantile, and PIT index counts
lv = forecast_format.CRPS_LEVELS
rel, pit = {}, {}
for m, fc in fcs.items():
    q = fc[[forecast_format.qcol(a) for a in lv]].to_numpy()
    below = q >= y.to_numpy()[:, None]                # y <= q_a
    rel[m] = below.mean(0)
    k = (q < y.to_numpy()[:, None]).sum(1)           # 0..99 quantiles below y
    pit[m] = np.bincount(k, minlength=len(lv) + 1)
pd.DataFrame(rel, index=pd.Index(lv, name="level")).to_csv(f"{OUT}/reliability.csv")
pd.DataFrame(pit, index=pd.Index(range(len(lv) + 1), name="k")).to_csv(f"{OUT}/pit_counts.csv")
print("wrote daily_losses.csv, dm_per_industry.csv, reliability.csv, pit_counts.csv")
