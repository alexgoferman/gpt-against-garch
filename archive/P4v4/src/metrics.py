"""Per-observation losses and summary scores. All take y (Series) and a forecast table aligned to it."""
import numpy as np
import pandas as pd

from .forecast_format import CRPS_LEVELS, qcol


def crps(y, fc):
    """CRPS ~= 2 * mean pinball loss over the uniform quantile grid (same rule for every model)."""
    q = fc[[qcol(a) for a in CRPS_LEVELS]].to_numpy()
    e = y.to_numpy()[:, None] - q
    pin = np.maximum(CRPS_LEVELS * e, (CRPS_LEVELS - 1) * e)
    return pd.Series(2 * pin.mean(1), index=y.index)


def covered(y, fc, level):
    a = (1 - level) / 2
    return ((y >= fc[qcol(a)]) & (y <= fc[qcol(1 - a)])).astype(float)


def qlike(y, fc):
    """QLIKE with r^2 as the variance proxy: r^2/s^2 + log s^2 (Patton form, robust to r=0)."""
    s2 = fc["sigma"] ** 2
    return y**2 / s2 + np.log(s2)


def direction_hit(y, fc):
    """1 if sign(forecast mean) == sign(r); NaN when the forecast mean is exactly 0 (no call)."""
    m = fc["mean"]
    hit = (np.sign(m) == np.sign(y)).astype(float)
    return hit.where((m != 0) & (y != 0))


def losses(y, fc):
    return pd.DataFrame({"CRPS": crps(y, fc), "Cov90": covered(y, fc, 0.90), "Cov95": covered(y, fc, 0.95),
                         "QLIKE": qlike(y, fc), "HitRate": direction_hit(y, fc)})


def summary(loss_by_model):
    return pd.DataFrame({m: l.mean() for m, l in loss_by_model.items()}).T
