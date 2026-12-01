"""Common forecast table every model writes: index (date, series); columns mean, sigma, q-grid."""
import numpy as np
import pandas as pd

CRPS_LEVELS = np.round(np.arange(0.01, 1.0, 0.01), 3)          # uniform grid for CRPS
LEVELS = np.unique(np.concatenate([CRPS_LEVELS, [0.025, 0.975]]))  # + 95% interval ends
QCOLS = [f"q{a:g}" for a in LEVELS]


def make_table(dates, series, mean, sigma, qmat):
    idx = pd.MultiIndex.from_arrays([pd.DatetimeIndex(dates), np.asarray(series)], names=["date", "series"])
    df = pd.DataFrame(np.asarray(qmat), index=idx, columns=QCOLS)
    df.insert(0, "sigma", np.asarray(sigma))
    df.insert(0, "mean", np.asarray(mean))
    return df.sort_index()


def from_samples(dates, series, samples):
    """samples: (n, n_samples) array."""
    return make_table(dates, series, samples.mean(1), samples.std(1, ddof=1),
                      np.quantile(samples, LEVELS, axis=1).T)


def qcol(a):
    return f"q{a:g}"


def save(df, path):
    df.to_parquet(path)


def load(path):
    return pd.read_parquet(path)
