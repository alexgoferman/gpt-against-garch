"""Diebold-Mariano tests on loss differentials."""
import numpy as np
import pandas as pd
from scipy import stats


def dm_test(d, lags=None):
    """DM statistic for mean(d)=0 with Newey-West variance. d: 1-D loss differential series."""
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    T = len(d)
    lags = int(np.floor(4 * (T / 100) ** (2 / 9))) if lags is None else lags
    u = d - d.mean()
    lrv = u @ u / T
    for k in range(1, lags + 1):
        lrv += 2 * (1 - k / (lags + 1)) * (u[k:] @ u[:-k]) / T
    stat = d.mean() / np.sqrt(lrv / T)
    return stat, 2 * stats.norm.sf(abs(stat))


def dm_pooled(loss_a, loss_b):
    """Average the differential across series each day, then DM over days. stat<0 => a better."""
    d = (loss_a - loss_b).groupby(level="date").mean()
    return dm_test(d.values)


def dm_per_series(loss_a, loss_b, alpha=0.05):
    """Share of series where a is significantly better / worse than b."""
    res = (loss_a - loss_b).groupby(level="series").apply(lambda s: pd.Series(dm_test(s.values), ["stat", "p"]))
    res = res.unstack()
    sig = res["p"] < alpha
    return {"a_better": (sig & (res["stat"] < 0)).mean(), "a_worse": (sig & (res["stat"] > 0)).mean()}


def dm_table(loss_by_model, metric, ref):
    rows = []
    for m, l in loss_by_model.items():
        if m == ref:
            continue
        stat, p = dm_pooled(l[metric], loss_by_model[ref][metric])
        rows.append({"model": m, "vs": ref, "metric": metric, "DM_stat": stat, "p_value": p,
                     **dm_per_series(l[metric], loss_by_model[ref][metric])})
    return pd.DataFrame(rows)
