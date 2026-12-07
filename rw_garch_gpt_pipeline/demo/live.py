"""Day forecasts computed live on a CPU (same steps as notebooks/demo.ipynb): the trained 3.36M GPT and the
rolling GARCH(1,1)-t for one industry and day. Needs demo/gpt_base_3.36M.pt; the data file is downloaded once."""
import io
import sys
import urllib.request
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))                       # src/ lives one folder up
warnings.filterwarnings("ignore")

from src import garch_rolling  # noqa: E402
from src.forecast import bin_probs, contexts, exact_summary, forecast  # noqa: E402
from src.forecast_format import LEVELS, qcol  # noqa: E402
from src.setup import config, prepare  # noqa: E402
from src.tokenizer import MISSING  # noqa: E402
from src.train_base import load_model  # noqa: E402

CKPT = ROOT / "demo/gpt_base_3.36M.pt"
FRENCH = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_daily_CSV.zip"
QS = [0.05, 0.25, 0.5, 0.75, 0.95]
GPT, GARCH = "GPT 3.36M (main)", "GARCH(1,1) rolling"


def get_data(cfg):
    """The data file is not in git (dataset/ is ignored): download it from the French library if missing."""
    path = ROOT / cfg["paths"]["data_csv"]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(FRENCH, timeout=60) as r:
            path.write_bytes(zipfile.ZipFile(io.BytesIO(r.read())).read(path.name))


def load():
    """Data, tokenizer (learned on <= 2010) and the trained model; done once."""
    cfg = config()
    get_data(cfg)
    cfg["garch"]["n_jobs"] = 1
    df, tok, ids, _ = prepare(cfg, 256)
    gpt = load_model(str(CKPT), "cpu").eval()
    return dict(cfg=cfg, df=df, tok=tok, ids=ids, gpt=gpt, C=gpt.settings["context"])


def snap(m, industry, day):
    """First trading day on or after `day` with a return, and at least 2,520 returns before it (GARCH window)."""
    idx = m["df"][industry].dropna().index
    day = max(pd.Timestamp(day), idx[m["cfg"]["garch"]["rolling"]["window"] + 23])
    return idx[min(idx.searchsorted(day), len(idx) - 1)]


def one_day(m, industry, day):
    """One row per model (mean, sigma, quantiles) and the actual return."""
    df, tok = m["df"], m["tok"]
    s, pos = df.columns.get_loc(industry), df.index.get_loc(day)
    ctx = torch.from_numpy(contexts(m["ids"], np.array([pos]), np.array([s]), m["C"], MISSING))  # 512 days before
    p = bin_probs(m["gpt"], ctx, tok, "base").double().numpy()[0]
    mean, sd, q = exact_summary(p[None], tok.bin_values([industry])[0][None])
    fc, _ = garch_rolling.forecast(df[[industry]], m["cfg"], day, day)       # refit on the 2,520 returns before
    at = [int(np.argmin(abs(LEVELS - a))) for a in QS]
    t = pd.DataFrame({GARCH: [fc.iloc[0]["mean"], fc.iloc[0]["sigma"], *[fc.iloc[0][qcol(a)] for a in QS]],
                      GPT: [mean[0], sd[0], *q[0][at]]}, index=["mean", "sigma", *map(qcol, QS)]).T
    return t, float(df[industry].iloc[pos])


def window(m, industry, day, before=40, after=20):
    """sigma of both models and realised |r| x sqrt(pi/2) over the trading days around `day`."""
    df, s = m["df"], m["df"].columns.get_loc(industry)
    pos = df.index.get_loc(day)
    lo, hi = df.index[max(pos - before, 0)], df.index[min(pos + after, len(df) - 1)]
    g = forecast(m["gpt"], m["tok"], m["ids"][s:s + 1], df[[industry]], lo, hi, "base", 64, "cpu")
    h, _ = garch_rolling.forecast(df[[industry]], m["cfg"], lo, hi)
    r = df[industry].loc[lo:hi]
    return pd.DataFrame({GARCH: h["sigma"].values, GPT: g["sigma"].values,
                         "|r| x sqrt(pi/2)": r.abs().values * np.sqrt(np.pi / 2)}, index=r.index)
