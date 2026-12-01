"""Write the training series (<=2010) and validation series (2011-2015) as GluonTS Arrow
files, the format Chronos' scripts/training/train.py reads.

Each industry becomes one series (leading missing days dropped).
Example:
    python src/prepare_finetune_data.py --start 1970-01-01
"""
import argparse, os
import numpy as np
from gluonts.dataset.arrow import ArrowWriter
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "shared"))  # shared/data_utils.py
from data_utils import load_french49, TRAIN_END, VAL_START, VAL_END
from preprocess import OUT   # <repo>/data/processed

p = argparse.ArgumentParser()
p.add_argument("--table", default="value", choices=["value", "equal"])
p.add_argument("--start", default="1926-07-01", help="first training date, e.g. 1970-01-01")
a = p.parse_args()

df = load_french49(a.table)
os.makedirs(OUT, exist_ok=True)
for name, part in [("train", df.loc[a.start:TRAIN_END]), ("val", df.loc[VAL_START:VAL_END])]:
    series = []
    for col in part.columns:
        s = part[col]
        s = s.loc[s.first_valid_index():] if s.first_valid_index() is not None else s.iloc[:0]
        if len(s) < 600:
            continue
        series.append({"start": s.index[0], "target": s.to_numpy(dtype=np.float32)})
    path = str(OUT / f"french49_{a.table}_{name}.arrow")
    ArrowWriter(compression="lz4").write_to_file(series, path=path)
    n = sum(len(x["target"]) for x in series)
    print(f"{path}: {len(series)} series, {n:,} daily values (~tokens)")
