"""Score sample forecasts (.npz from chronos_zero_shot.py, or GARCH / random walk in the same format)
against realized returns with CRPS, and rank them.

CRPS is in decimal-return units (lower is better); the table also shows it in basis points.

Examples:
    python src/score_forecasts.py results/forecasts/*_val_every5.npz --out results/val_screening.csv
    python src/score_forecasts.py results/forecasts/ft_*_val_every5.npz --top 3   # print the 3 best names
"""
import argparse, os
import numpy as np
import pandas as pd
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "shared"))  # shared/data_utils.py
from data_utils import load_french49


def crps_samples(samples: np.ndarray, y: np.ndarray) -> np.ndarray:
    """CRPS of an empirical distribution. samples [..., m], y [...] -> [...].

    Equals E|X - y| - 0.5 E|X - X'| for X, X' drawn from the m samples, computed in O(m log m)
    with the sorted-sample formula: (2/m^2) * sum_i (x_(i) - y) * (m * 1{y < x_(i)} - i + 1/2).
    """
    x = np.sort(samples, axis=-1)
    m = x.shape[-1]
    i = np.arange(1, m + 1)
    y = y[..., None]
    return (2.0 / m**2) * np.sum((x - y) * (m * (y < x) - i + 0.5), axis=-1)


def score_file(path: str, returns: pd.DataFrame) -> dict:
    f = np.load(path, allow_pickle=True)   # our own files; older ones stored industries as an object array
    dates = pd.to_datetime(f["dates"])
    industries = [str(s) for s in f["industries"]]
    y = returns.loc[dates, industries].to_numpy(np.float64)              # [n_days, 49]
    s = f["samples"].astype(np.float64)
    c = crps_samples(s, y)                                               # [n_days, 49]
    ok = ~np.isnan(c)
    # share of actual returns inside the forecast's 5%-95% range (should be ~90%)
    # 真实收益落在预测 5%–95% 区间内的比例（应接近 90%）
    lo, hi = np.quantile(s, 0.05, axis=-1), np.quantile(s, 0.95, axis=-1)
    name = os.path.basename(path).removesuffix(".npz")
    return {"name": name, "n_days": len(dates), "n_scored": int(ok.sum()),
            "crps": float(c[ok].mean()), "crps_bp": float(c[ok].mean() * 1e4),
            "cover90": float(((y >= lo) & (y <= hi))[ok].mean())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    p.add_argument("--table", default="value", choices=["value", "equal"])
    p.add_argument("--out", help="write the ranked table to this CSV")
    p.add_argument("--top", type=int, help="only print the names of the K best files, one per line")
    a = p.parse_args()

    returns = load_french49(a.table)
    df = pd.DataFrame([score_file(f, returns) for f in a.files]).sort_values("crps").reset_index(drop=True)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        df.to_csv(a.out, index=False)
    if a.top:
        print("\n".join(df["name"].head(a.top)))
    else:
        print(df.to_string(index=False, float_format=lambda v: f"{v:.6g}"))


if __name__ == "__main__":
    main()
