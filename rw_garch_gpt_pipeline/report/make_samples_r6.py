"""Real samples from the trained 3.36M GPT (CPU): 20 paths of 40 trading days for one industry, sampled token by token
from the 512 days before the start, decoded to returns, against what happened. Run from P4v4/:
python report/make_samples_r6.py   ->  report/figures_r6/fig12_samples.png"""
import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, ".")
from src.setup import config, prepare          # noqa: E402
from src.train_base import load_model          # noqa: E402

INDUSTRY, START, DAYS, PATHS = "Banks", "2019-12-31", 40, 20
cfg = config()
df, tok, ids, _ = prepare(cfg, 256)
gpt = load_model("demo/gpt_base_3.36M.pt", "cpu").eval()
C, fb = gpt.settings["context"], tok.first_bin
s, pos = df.columns.get_loc(INDUSTRY), df.index.get_loc(df.loc[:START].index[-1])
values = tok.bin_values([INDUSTRY])[0]

torch.manual_seed(0)
x = torch.from_numpy(np.repeat(ids[s:s + 1, pos - C + 1:pos + 1], PATHS, 0))   # the 512 days up to START
with torch.no_grad():
    for _ in range(DAYS):
        p = torch.softmax(gpt(x[:, -C:], last=1)[:, -1, fb:].float(), -1)       # return bins only
        x = torch.cat([x, fb + torch.multinomial(p, 1)], 1)
paths = values[x[:, C:].numpy() - fb]                                          # % returns
actual = df[INDUSTRY].iloc[pos + 1:pos + 1 + DAYS].to_numpy()
days = df.index[pos + 1:pos + 1 + DAYS]

plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 9, "axes.titlesize": 9.5,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})
fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.5), gridspec_kw={"width_ratios": [1.6, 1], "wspace": 0.35})
cum = lambda r: 100 * (np.cumprod(1 + r / 100, -1) - 1)
for k in range(PATHS):
    a.plot(days, cum(paths[k]), color="#4f95e6", lw=0.7, alpha=0.6, label="GPT samples" if k == 0 else None)
a.plot(days, cum(actual), color="black", lw=1.6, label="actual")
a.axhline(0, color="#444444", lw=0.6)
a.set(ylabel="cumulative return (%)")
a.set_title(f"(a) {INDUSTRY}: 20 sampled paths after {START}", loc="left")
a.legend(loc="lower left")
a.xaxis.set_major_locator(mdates.MonthLocator()); a.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
bins = np.linspace(-6, 6, 41)
b.hist(paths.ravel(), bins=bins, density=True, color="#4f95e6", alpha=0.7, label="sampled days")
b.hist(df[INDUSTRY].loc["2015":"2019"].clip(-6, 6), bins=bins, density=True, histtype="step", color="black",
       lw=1.2, label="actual 2015–2019")
b.set(xlabel="daily return (%)", yticks=[])
b.set_title("(b) Daily returns", loc="left"); b.legend(loc="upper left", fontsize=7.5)
Path("report/figures_r6").mkdir(exist_ok=True)
fig.savefig("report/figures_r6/fig12_samples.png", facecolor="white")
print("sd of sampled days", paths.std().round(3), "| actual sd 2015-19", df[INDUSTRY].loc["2015":"2019"].std().round(3),
      "| sampled 40-day cum. return range", cum(paths)[:, -1].min().round(1), cum(paths)[:, -1].max().round(1),
      "| actual", cum(actual)[-1].round(1))
