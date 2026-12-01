"""Random-walk floor: zero mean, normal with trailing historical volatility."""
import numpy as np
import pandas as pd
from scipy import stats

from .forecast_format import LEVELS, make_table


def forecast(df, cfg, lo, hi):
    w = cfg["random_walk"]["window"]
    sig = df.rolling(w, min_periods=w // 2).std().shift(1).loc[lo:hi]  # past w days only
    long = sig.stack().dropna().rename("sigma")
    z = stats.norm.ppf(LEVELS)
    s = long.values
    return make_table(long.index.get_level_values(0), long.index.get_level_values(1),
                      np.zeros(len(s)), s, s[:, None] * z[None, :])
