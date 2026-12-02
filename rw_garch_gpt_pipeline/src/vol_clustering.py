"""Volatility clustering: measure it in the data, and check whether each model absorbs it."""
import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import acf


def acf_profile(df, max_lag):
    """Mean ACF across series of r, |r| and r^2 (r ~ 0, |r| and r^2 persistent => clustering)."""
    out = {}
    for name, f in {"r": lambda s: s, "|r|": np.abs, "r^2": np.square}.items():
        acfs = [acf(f(df[c].dropna()), nlags=max_lag, fft=True)[1:] for c in df]
        out[name] = np.mean(acfs, axis=0)
    return pd.DataFrame(out, index=pd.RangeIndex(1, max_lag + 1, name="lag"))


def clustering_tests(df, lags=(5, 10, 20)):
    """Per series: Ljung-Box on r and r^2, Engle ARCH-LM on r."""
    rows = []
    for c in df:
        s = df[c].dropna()
        lb_r = acorr_ljungbox(s, lags=list(lags))["lb_pvalue"]
        lb_r2 = acorr_ljungbox(s**2, lags=list(lags))["lb_pvalue"]
        row = {"series": c}
        for L in lags:
            row[f"LB_r_p{L}"] = lb_r[L]
            row[f"LB_r2_p{L}"] = lb_r2[L]
        row["ARCH_LM_p"] = het_arch(s - s.mean(), nlags=max(lags))[1]
        rows.append(row)
    return pd.DataFrame(rows).set_index("series")


def residual_clustering(y, fc, lags=10):
    """Ljung-Box on squared standardized residuals z^2 = ((r-mean)/sigma)^2 per series.
    Low rejection share => the model's sigma captures the clustering."""
    z2 = ((y - fc["mean"]) / fc["sigma"]) ** 2
    pvals = z2.groupby(level="series").apply(
        lambda s: acorr_ljungbox(s.dropna(), lags=[lags])["lb_pvalue"].iloc[0])
    return pvals
