"""GARCH(p,q)-t: parameters estimated once on <= train_end, then filtered forward with fixed params."""
import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats

from .forecast_format import LEVELS, make_table
from .garch_order import fit_garch


def fit_params(train_df, orders, cfg):
    g = cfg["garch"]
    return {c: fit_garch(train_df[c].dropna(), int(orders.loc[c, "p"]), int(orders.loc[c, "q"]),
                         g["dist"], g["mean"]).params
            for c in orders.index}


def fit_fixed(train_df, p, q, cfg):
    """One order for every series (the plain GARCH(1,1)). A fit that does not converge is tried again with more
    iterations. Returns params and a table (p, q, bic, converged) that `forecast` accepts as `orders`."""
    g = cfg["garch"]
    params, rows = {}, []
    for c in train_df.columns:
        r = train_df[c].dropna()
        res = fit_garch(r, p, q, g["dist"], g["mean"])
        if res.convergence_flag != 0:
            res = arch_model(r, mean=g["mean"], vol="GARCH", p=p, q=q, dist=g["dist"]).fit(
                disp="off", options={"maxiter": 2000})
        params[c] = res.params
        rows.append({"series": c, "p": p, "q": q, "bic": res.bic, "converged": res.convergence_flag == 0})
    return params, pd.DataFrame(rows).set_index("series")


def forecast(df, orders, params, cfg, lo, hi):
    """1-step forecasts for dates in [lo, hi]. sigma_t uses returns up to t-1 only."""
    g = cfg["garch"]
    out = []
    for c in orders.index:
        r = df[c].dropna()
        am = arch_model(r, mean=g["mean"], vol="GARCH", p=int(orders.loc[c, "p"]),
                        q=int(orders.loc[c, "q"]), dist=g["dist"])
        res = am.fix(params[c])
        sig = res.conditional_volatility.loc[lo:hi]
        mu, nu = params[c]["mu"], params[c]["nu"]
        z = stats.t.ppf(LEVELS, nu) * np.sqrt((nu - 2) / nu)  # unit-variance t quantiles
        out.append(make_table(sig.index, [c] * len(sig), np.full(len(sig), mu), sig.values,
                              mu + sig.values[:, None] * z[None, :]))
    return pd.concat(out).sort_index()
