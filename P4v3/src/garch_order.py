"""Choose GARCH(p,q) per series by information criterion, on training data (<= train_end) only."""
import itertools

import pandas as pd
from arch import arch_model
from joblib import Parallel, delayed


def fit_garch(r, p, q, dist="t", mean="Constant"):
    return arch_model(r, mean=mean, vol="GARCH", p=p, q=q, dist=dist).fit(disp="off")


def _grid_one(name, r, cfg, cache):
    g = cfg["garch"]
    rows = []
    for p, q in itertools.product(g["p_values"], g["q_values"]):
        try:
            res = fit_garch(r, p, q, g["dist"], g["mean"])
            rows.append({"series": name, "p": p, "q": q, "bic": res.bic, "aic": res.aic,
                         "converged": res.convergence_flag == 0})
        except Exception:
            rows.append({"series": name, "p": p, "q": q, "bic": float("nan"),
                         "aic": float("nan"), "converged": False})
    out = pd.DataFrame(rows)
    if cache is not None:                                             # saved as soon as this industry is done
        out.to_csv(cache / f"{name}.csv", index=False)
    return out


def ic_grid(train_df, cfg, cache=None):
    """Information criterion for every (series, p, q). With `cache` (a folder), each industry's 49 fits are
    saved when finished, and industries already in the folder are loaded instead of fitted again."""
    todo = list(train_df.columns)
    done = []
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
        done = [pd.read_csv(cache / f"{c}.csv") for c in todo if (cache / f"{c}.csv").exists()]
        todo = [c for c in todo if not (cache / f"{c}.csv").exists()]
        print(f"GARCH search: {len(done)} industries already done, {len(todo)} to fit")
    jobs = (delayed(_grid_one)(c, train_df[c].dropna(), cfg, cache) for c in todo)
    out = Parallel(n_jobs=cfg["garch"]["n_jobs"])(jobs) if todo else []
    return pd.concat(done + out, ignore_index=True)


def select_orders(grid, cfg):
    """Best converged (p,q) per series by the configured criterion."""
    crit = cfg["garch"]["criterion"]
    ok = grid[grid["converged"]].dropna(subset=[crit])
    best = ok.loc[ok.groupby("series")[crit].idxmin()]
    return best.set_index("series")[["p", "q", crit]]
