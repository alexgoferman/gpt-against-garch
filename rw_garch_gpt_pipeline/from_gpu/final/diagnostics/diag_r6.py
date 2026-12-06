"""Round 6 forecast diagnostics for the report figures, with the rolling GARCH(1,1) as the reference.
Reads outputs/forecasts/test, writes diagnostics_r6/ only. Run from ~/neel-p4v4:  ~/neel-venv/bin/python diagnostics_r6/diag_r6.py"""
import numpy as np
import pandas as pd

from src import forecast_format, metrics, stats_tests
from src.data import load_returns
from src.setup import config, out_path, load_choices

OUT, REF = "diagnostics_r6", "garch11_rolling"
cfg = config()
ch = load_choices(cfg)
models = (["rw", REF, ch["garch_pq"]] + [f"gpt_base_{n}" for n in ch["bases"]]
          + [f"chronos_{s}_public" for s in cfg["forecast"]["public_models"]])
fcs = {m: forecast_format.load(out_path(cfg, "forecasts", "test", f"{m}.parquet")) for m in models}
y_all = load_returns(cfg).stack().dropna().rename_axis(["date", "series"])
idx = y_all.index
for fc in fcs.values():
    idx = idx.intersection(fc.index)
y = y_all.loc[idx]
fcs = {m: fc.loc[idx] for m, fc in fcs.items()}
print(f"{len(idx):,} industry-days, models {list(fcs)}")
loss = {m: metrics.losses(y, fc) for m, fc in fcs.items()}

# 1. daily cross-industry mean losses (rolling plots)
daily = pd.concat({m: l[["CRPS", "QLIKE"]].groupby(level="date").mean() for m, l in loss.items()}, axis=1)
daily.columns = [f"{m}|{k}" for m, k in daily.columns]
daily.to_csv(f"{OUT}/daily_losses.csv")

# 2. per-industry DM against the reference
rows = []
for m in fcs:
    if m == REF:
        continue
    for k in ("CRPS", "QLIKE"):
        d = loss[m][k] - loss[REF][k]
        for s, ds in d.groupby(level="series"):
            stat, p = stats_tests.dm_test(ds.values)
            rows.append({"model": m, "metric": k, "series": s, "stat": stat, "p": p, "mean_diff": ds.mean()})
pd.DataFrame(rows).to_csv(f"{OUT}/dm_per_industry.csv", index=False)

# 3. reliability and PIT counts
lv = forecast_format.CRPS_LEVELS
rel, pit = {}, {}
for m, fc in fcs.items():
    q = fc[[forecast_format.qcol(a) for a in lv]].to_numpy()
    rel[m] = (q >= y.to_numpy()[:, None]).mean(0)
    pit[m] = np.bincount((q < y.to_numpy()[:, None]).sum(1), minlength=len(lv) + 1)
pd.DataFrame(rel, index=pd.Index(lv, name="level")).to_csv(f"{OUT}/reliability.csv")
pd.DataFrame(pit, index=pd.Index(range(len(lv) + 1), name="k")).to_csv(f"{OUT}/pit_counts.csv")

# 4. daily mean predicted sigma and |r| (sigma plot)
sig = pd.concat({m: fc["sigma"].groupby(level="date").mean() for m, fc in fcs.items()}, axis=1)
sig["abs_r"] = y.abs().groupby(level="date").mean()
sig.to_csv(f"{OUT}/daily_sigma.csv")

# 5. forecast centre: mean forecast mean and median vs the realised mean (the CRPS-vs-QLIKE question)
med = forecast_format.qcol(0.5)
pd.DataFrame({m: {"mean_of_mean": fc["mean"].mean(), "mean_of_median": fc[med].mean(), "realised_mean": y.mean(),
                  "share_below_median": (y < fc[med]).mean()} for m, fc in fcs.items()}).T.to_csv(f"{OUT}/centre.csv")
print("wrote", OUT)
