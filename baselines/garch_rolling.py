"""GARCH-t refit monthly on a rolling window: the project's GARCH(1,1) benchmark and the GARCH(p,q) extra.

Runs the rolling GARCH code in rw_garch_gpt_pipeline/src/garch_rolling.py with the settings of
rw_garch_gpt_pipeline/config.yaml, on the shared data (percent returns), and writes the forecast tables to
rw_garch_gpt_pipeline/outputs/forecasts/test/, where evaluation/ and notebook 8 read them.
CPU only, about a minute on a laptop.

    python baselines/garch_rolling.py                 # GARCH(1,1)-t, the benchmark
    python baselines/garch_rolling.py --orders bic    # GARCH(p,q)-t, per-industry BIC orders from <= 2010
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
PIPE = ROOT / "rw_garch_gpt_pipeline"
sys.path.insert(0, str(ROOT / "data"))
sys.path.insert(0, str(PIPE))
from data_utils import TEST_START, load_french49           # noqa: E402
from src import forecast_format, garch_rolling              # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--orders", choices=["11", "bic"], default="11",
               help="11 = GARCH(1,1) for every industry; bic = each industry's BIC order on <= 2010")
a = p.parse_args()

cfg = yaml.safe_load(open(PIPE / "config.yaml"))
df = load_french49("value") * 100                          # percent, as in the shared forecast format
orders, name = None, "garch11_rolling"
if a.orders == "bic":
    orders = pd.read_csv(PIPE / "from_gpu/final/outputs/1_data/garch_orders.csv", index_col=0)
    name = "garch_rolling"

t = time.time()
fc, fits = garch_rolling.forecast(df, cfg, TEST_START, None, orders=orders)
out = PIPE / "outputs" / "forecasts" / "test" / f"{name}.parquet"
out.parent.mkdir(parents=True, exist_ok=True)
forecast_format.save(fc, out)
print(f"{name}: {len(fits):,} fits, converged {fits['converged'].mean():.1%}, {len(fc):,} forecasts, "
      f"{time.time() - t:.0f}s -> {out.relative_to(ROOT)}")
