"""Load the Kenneth French 49-industry daily file and split it by time."""
import pandas as pd

from .utils import ROOT


def load_returns(cfg):
    """Daily returns in percent, DatetimeIndex x industries, missing -> NaN."""
    path = ROOT / cfg["paths"]["data_csv"]
    lines = path.read_text().splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip() == cfg["data"]["block"]) + 1
    end = next((i for i in range(start + 1, len(lines)) if not lines[i].strip()), len(lines))

    header = [c.strip() for c in lines[start].split(",")[1:]]
    rows = [l.split(",") for l in lines[start + 1:end]]
    df = pd.DataFrame([[float(x) for x in r[1:]] for r in rows], columns=header,
                      index=pd.to_datetime([r[0].strip() for r in rows], format="%Y%m%d"))
    df = df.mask(df <= -99.99)

    if cfg["data"]["series"] != "all":
        df = df[cfg["data"]["series"]]
    return df


def split_dates(cfg):
    d = cfg["data"]
    return {
        "train": (None, pd.Timestamp(d["train_end"])),
        "val": (pd.Timestamp(d["val_start"]), pd.Timestamp(d["val_end"])),
        "test": (pd.Timestamp(d["test_start"]), None),
    }


def slice_split(df, cfg, split):
    lo, hi = split_dates(cfg)[split]
    return df.loc[lo:hi]


def train_data(df, cfg):
    """Only data up to train_end, used for every estimation / training step."""
    return slice_split(df, cfg, "train")
