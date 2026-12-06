"""Score forecast tables (shared parquet format) of any model with the shared rules in src/metrics.py and stats_tests.py.

Every model is scored on the same (date, industry) set, in percent returns. The random walk is
rebuilt here with src/random_walk.py (252-day window, at least 126 returns), so it uses the
same rule as the other rows.

Example (from the repository root):
    python evaluation/score_tables.py chronos/results/forecasts/chronos_mini_public_value_test.parquet \
        chronos/results/forecasts/chronos_ft_value_test.parquet outputs/forecasts/test/garch.parquet \
        --out chronos/results/test_scores.csv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))   # data/data_utils.py
from data_utils import TEST_START, VAL_END, VAL_START, load_french49

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rw_garch_gpt_pipeline"))   # its src/ as package "src"
from src import metrics, random_walk, stats_tests   # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("files", nargs="+", help="forecast tables (.parquet)")
p.add_argument("--table", default="value", choices=["value", "equal"])
p.add_argument("--period", default="test", choices=["val", "test"])
p.add_argument("--no_rw", action="store_true", help="do not add the random walk")
p.add_argument("--out", help="write the score table to this CSV (DM tests go to *_dm.csv)")
a = p.parse_args()

df = load_french49(a.table) * 100.0
lo, hi = (VAL_START, VAL_END) if a.period == "val" else (TEST_START, None)

fcs = {}
if not a.no_rw:
    fcs["rw"] = random_walk.forecast(df, {"random_walk": {"window": 252}}, lo, hi)
for f in a.files:
    name = Path(f).stem.replace(f"_{a.table}_{a.period}", "")
    fc = pd.read_parquet(f)
    # tables written by other pandas versions may store dates as datetime64[us]; align to [ns]
    fcs[name] = fc.set_axis(fc.index.set_levels(fc.index.levels[0].astype("datetime64[ns]"), level=0))

y = df.loc[lo:hi].stack().dropna().rename_axis(["date", "series"])
idx = y.index
for fc in fcs.values():
    idx = idx.intersection(fc.index)
y = y.loc[idx]
fcs = {m: fc.loc[idx] for m, fc in fcs.items()}
print(f"{a.period}: {len(idx):,} forecasts on {idx.get_level_values(0).nunique():,} days, models {list(fcs)}")

loss = {m: metrics.losses(y, fc) for m, fc in fcs.items()}
table = metrics.summary(loss)
table.insert(1, "CRPS_bp", table["CRPS"] * 100)            # percent -> basis points
table["width90"] = {m: (fc["q0.95"] - fc["q0.05"]).mean() for m, fc in fcs.items()}

names = list(fcs)
dm = []
for i, m1 in enumerate(names):
    for m2 in names[i + 1:]:
        for metric in ("CRPS", "QLIKE"):
            stat, pval = stats_tests.dm_pooled(loss[m2][metric], loss[m1][metric])
            dm.append({"model": m2, "vs": m1, "metric": metric, "DM_stat": stat, "p_value": pval})
dm = pd.DataFrame(dm)

pd.set_option("display.width", 200)
print("\nScores (percent returns; CRPS_bp = CRPS in basis points; Cov90/95 target 0.90/0.95):")
print(table.round(4))
print("\nDiebold-Mariano, pooled over industries per day (stat < 0: `model` better than `vs`):")
print(dm.round(4).to_string(index=False))
if a.out:
    table.to_csv(a.out)
    dm.to_csv(a.out.replace(".csv", "_dm.csv"), index=False)
    print("saved", a.out)
