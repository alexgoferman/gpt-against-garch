"""GARCH-t refit every month on a rolling window: (1,1) is the brief's benchmark; per-industry (p,q) orders also work.

Each month's parameters are estimated on the `window` returns before its first trading day. Within the month,
sigma_t is filtered daily with those fixed parameters, from returns up to t-1 only, as in garch_model.forecast.
"""
import numpy as np
import pandas as pd
from arch import arch_model
from joblib import Parallel, delayed
from scipy import stats

from .forecast_format import LEVELS, make_table


def _model(r, g, p, q):
    return arch_model(r, mean=g["mean"], vol="GARCH", p=p, q=q, dist=g["dist"])


def _one_series(name, r, months, g, p, q):
    """r: one industry's returns. months: (first, last) trading day of each forecast month."""
    tables, fits, prev = [], [], None
    for first, last in months:
        past = r[r.index < first].iloc[-g["rolling"]["window"]:]          # strictly before the month
        res = _model(past, g, p, q).fit(disp="off")
        if res.convergence_flag != 0:                                     # retry with more iterations
            res = _model(past, g, p, q).fit(disp="off", options={"maxiter": 2000})
        converged = res.convergence_flag == 0
        params = res.params if converged or prev is None else prev        # else keep last month's
        prev = params
        seg = r[(r.index >= past.index[0]) & (r.index <= last)]
        sig = _model(seg, g, p, q).fix(params).conditional_volatility.loc[first:last]
        mu, nu = params["mu"], params["nu"]
        z = stats.t.ppf(LEVELS, nu) * np.sqrt((nu - 2) / nu)              # unit-variance t quantiles
        tables.append(make_table(sig.index, [name] * len(sig), np.full(len(sig), mu), sig.values,
                                 mu + sig.values[:, None] * z[None, :]))
        fits.append({"series": name, "p": p, "q": q, "month": first, "fit_from": past.index[0],
                     "fit_to": past.index[-1], "n": len(past), "converged": converged, "reused": not converged and len(fits) > 0,
                     **params.to_dict()})
    return pd.concat(tables), fits


def forecast(df, cfg, lo, hi=None, orders=None):
    """1-step forecasts for every trading day in [lo, hi], refit monthly. Returns (forecast table, fits).
    orders: table with p, q per industry (e.g. 1_data/garch_orders.csv); default garch.simple_order for all."""
    g = cfg["garch"]
    pq = {c: (int(orders.loc[c, "p"]), int(orders.loc[c, "q"])) if orders is not None else tuple(g["simple_order"])
          for c in df.columns}
    days = df.loc[lo:hi].index
    by_month = days.to_series().groupby(days.to_period("M"))
    months = list(zip(by_month.min(), by_month.max()))
    out = Parallel(n_jobs=g["n_jobs"])(delayed(_one_series)(c, df[c].dropna(), months, g, *pq[c]) for c in df.columns)
    fits = pd.DataFrame([f for _, fl in out for f in fl])
    return pd.concat([t for t, _ in out]).sort_index(), fits
