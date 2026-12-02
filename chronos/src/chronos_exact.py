"""Chronos one-day-ahead forecasts with exact quantiles (no sampling), in the shared P4v4 table format.

Uses the same method as P4v4/src/public_chronos.py: one forward pass per (day, industry), then the
probabilities of all value bins give the exact mean, sigma and 99 quantiles. No top_k cutoff.
Works for the public model and for a fine-tuned checkpoint.

Returns are in percent, like P4v4, so every model is scored in the same units.

Output: results/forecasts/<name>_<table>_<period>.parquet
    index (date, series); columns mean, sigma, q0.01 ... q0.99, q0.025, q0.975

Example:
    python src/chronos_exact.py --name chronos_mini_public
    python src/chronos_exact.py --model checkpoints/lr1e-4/run-0/checkpoint-2000 --name chronos_ft
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from chronos import ChronosPipeline

import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "data"))  # data/data_utils.py
from data_utils import TEST_START, VAL_END, VAL_START, load_french49

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "rw_garch_gpt_pipeline"))   # its src/ as package "src"
from src.forecast import contexts, exact_summary, target_rows          # noqa: E402
from src.forecast_format import make_table                             # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--table", default="value", choices=["value", "equal"])
p.add_argument("--model", default="amazon/chronos-t5-mini")   # or a fine-tuned checkpoint dir
p.add_argument("--name", default="chronos_mini_public")
p.add_argument("--period", default="test", choices=["val", "test"])
p.add_argument("--context", type=int, default=512)
p.add_argument("--batch", type=int, default=64)
p.add_argument("--max_days", type=int, default=None, help="debug: only the first N days")
a = p.parse_args()

df = load_french49(a.table) * 100.0                     # percent, as in P4v4
lo, hi = (VAL_START, VAL_END) if a.period == "val" else (TEST_START, None)
if a.max_days:
    hi = df.loc[lo:].index[a.max_days - 1]

cuda = torch.cuda.is_available()
device = "cuda" if cuda else ("mps" if torch.backends.mps.is_available() else "cpu")
pipe = ChronosPipeline.from_pretrained(a.model, device_map=device,
                                       dtype=torch.bfloat16 if cuda else torch.float32)
print("model:", a.model, "| device:", device, flush=True)


@torch.no_grad()
def forecast(pipe, df, lo, hi, bs, context):
    """Same steps as P4v4/src/public_chronos.forecast (top_k = 0). The only change: probabilities move
    to the CPU before float64, because Apple GPUs (MPS) have no float64. Results are identical."""
    tok, m = pipe.tokenizer, pipe.model.model
    n_sp = tok.config.n_special_tokens
    idx = torch.clamp(torch.arange(tok.config.n_tokens) - n_sp - 1, 0, len(tok.centers) - 1)
    values = tok.centers[idx].double().numpy()[n_sp:]                  # value tokens only, ascending
    pos, s = target_rows(df, lo, hi)
    arr = df.to_numpy(np.float32).T
    out, t0 = [], time.time()
    for i in range(0, len(pos), bs):
        ctx = torch.from_numpy(contexts(arr, pos[i:i + bs], s[i:i + bs], context, np.nan))
        ids, mask, scale = tok.context_input_transform(ctx)            # Chronos's own mean scaling
        start = torch.full((len(ids), 1), m.config.decoder_start_token_id, device=m.device)
        logits = m(input_ids=ids.to(m.device), attention_mask=mask.to(m.device),
                   decoder_input_ids=start).logits[:, -1].float()[:, n_sp:]
        probs = torch.softmax(logits, -1).cpu().double().numpy()
        out.append(exact_summary(probs, np.outer(scale.double().numpy(), values)))
        if (i // bs) % 200 == 0:
            print(f"  {min(i + bs, len(pos)):,}/{len(pos):,}  {time.time() - t0:.0f}s", flush=True)
    mean, sd, q = (np.concatenate(x) for x in zip(*out))
    return make_table(df.index[pos], df.columns[s], mean, sd, q)


fc = forecast(pipe, df, lo, hi, a.batch, a.context)
os.makedirs("results/forecasts", exist_ok=True)
suffix = f"_first{a.max_days}" if a.max_days else ""
fn = f"results/forecasts/{a.name}_{a.table}_{a.period}{suffix}.parquet"
fc.to_parquet(fn)
print("saved", fn, fc.shape)
