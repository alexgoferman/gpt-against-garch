"""Final test results of all nine models, read from the saved outputs of main's final_results.ipynb
(copied to demo/data/). Nothing is recomputed, so every number is the one on GitHub."""
import io
import json
from pathlib import Path

import pandas as pd

NB = Path(__file__).resolve().parent / "data/final_results.ipynb"
REF = "GARCH(1,1) rolling"
MAIN3 = ["GARCH(1,1) rolling", "fine-tuned Chronos", "GPT 3.36M (main)"]


def _table(nb, marker):
    """The HTML table printed by the code cell whose source contains `marker`."""
    cell = next(c for c in nb["cells"] if c["cell_type"] == "code" and marker in "".join(c["source"]))
    html = next("".join(o["data"]["text/html"]) for o in cell["outputs"] if "text/html" in o.get("data", {}))
    return pd.read_html(io.StringIO(html))[0]


def load():
    nb = json.load(open(NB, encoding="utf-8"))
    overall = _table(nb, 'table["leftover clustering"]').set_index("Unnamed: 0").rename_axis(None)
    dm = _table(nb, 'dm("GARCH(1,1) rolling")')
    dm.columns = ["metric", "model", "DM", "p", "sig_better", "sig_worse"]
    ind = _table(nb, '"industries where best"').set_index("Unnamed: 0").rename_axis(None)
    regime = _table(nb, 'pd.qcut(vol21, 3').set_index("Unnamed: 0").rename_axis(None)
    year = _table(nb, "by_year = day_crps").set_index("date").rename_axis(None)
    year.columns = year.columns.astype(int)

    scores = overall[["CRPS (bp)", "QLIKE", "Cov90", "Cov95", "90% width", "leftover clustering"]]
    vs = pd.DataFrame(index=overall.index)
    for m in ["CRPS", "QLIKE"]:
        t = dm[dm["metric"] == m].set_index("model")
        vs[f"DM {m}"], vs[f"p {m}"] = t["DM"], t["p"]
    t = dm[dm["metric"] == "CRPS"].set_index("model")
    vs["better (of 49)"] = ind["industries better than GARCH(1,1)"]
    vs["sig. better"] = (t["sig_better"] * 49).round()                 # shares of 49 industries in the notebook
    vs["sig. worse"] = (t["sig_worse"] * 49).round()
    vs["best of 9"] = ind["industries where best"]
    vs.loc[REF] = float("nan")
    return dict(scores=scores, vs=vs, regime=regime, year=year)
