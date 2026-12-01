"""Rolling 1-day forecasts with exact mean, sigma and quantiles from the model's next-token probabilities.

mode "base":   the base model continues the series      [last C days]                  -> next day
mode "answer": SFT, answers only                        [last C-1 days, <forecast>]    -> next day
mode "worked": SFT, worked step first                   [last C-2 days, <forecast>]    -> <vol k>, then next day
               P(r) = sum_k P(vol k) * P(r | vol k): exact, one extra pass per level.
"""
import numpy as np
import torch

from .forecast_format import LEVELS, make_table
from .tokenizer import FORECAST, MISSING


def target_rows(df, lo, hi):
    """(day position, industry) of every observed return in [lo, hi]."""
    pos = np.where((df.index >= lo) & (df.index <= (hi or df.index[-1])))[0]
    p, s = np.nonzero(~np.isnan(df.to_numpy()[pos]))
    return pos[p], s


def contexts(arr, pos, s, C, fill):
    """The C values strictly before each position, filled on the left where history is short."""
    idx = pos[:, None] - C + np.arange(C)
    out = arr[s[:, None], np.clip(idx, 0, None)]
    out[idx < 0] = fill
    return out


def exact_summary(probs, values):
    """probs, values: (n, K), values ascending in each row. Mean, sd and quantiles at LEVELS."""
    mean = (probs * values).sum(1)
    sd = np.sqrt(np.clip((probs * values**2).sum(1) - mean**2, 0, None))
    cdf = np.cumsum(probs, 1)
    qi = np.stack([(cdf < a).sum(1) for a in LEVELS], 1)            # first bin with cdf >= a
    return mean, sd, np.take_along_axis(values, np.minimum(qi, values.shape[1] - 1), 1)


def _last_probs(model, x, keep):
    logits = model(x, last=1)[:, -1].float()
    return torch.softmax(logits[:, keep], -1)


@torch.no_grad()
def bin_probs(model, ctx, tok, mode):
    """ctx: (n, C) token ids. Returns (n, n_bins) probabilities of tomorrow's bin."""
    C, fb, n = model.settings["context"], tok.first_bin, len(ctx)
    bins = slice(fb, tok.vocabulary_size)
    mark = torch.full((n, 1), FORECAST, device=ctx.device)
    with torch.autocast(ctx.device.type, dtype=torch.bfloat16, enabled=ctx.device.type == "cuda"):
        if mode == "base":
            return _last_probs(model, ctx[:, -C:], bins)
        if mode == "answer":
            return _last_probs(model, torch.cat([ctx[:, -(C - 1):], mark], 1), bins)
        head = torch.cat([ctx[:, -(C - 2):], mark], 1)               # worked: first the volatility level
        p_vol = _last_probs(model, head, slice(2, fb))
        out = 0
        for k in range(tok.n_vol):
            vol = torch.full((n, 1), 2 + k, device=ctx.device)
            out = out + p_vol[:, k:k + 1] * _last_probs(model, torch.cat([head, vol], 1), bins)
        return out


def forecast(model, tok, ids, df, lo, hi, mode, batch, device):
    model.eval()
    C = model.settings["context"]
    pos, s = target_rows(df, lo, hi)
    out = []
    for i in range(0, len(pos), batch):
        ctx = torch.from_numpy(contexts(ids, pos[i:i + batch], s[i:i + batch], C, MISSING)).to(device)
        probs = bin_probs(model, ctx, tok, mode).double().cpu().numpy()
        out.append(exact_summary(probs, tok.bin_values(df.columns[s[i:i + batch]])))
        if (i // batch) % 50 == 0:
            print(f"  {min(i + batch, len(pos)):,}/{len(pos):,}", flush=True)
    mean, sd, q = (np.concatenate(x) for x in zip(*out))
    return make_table(df.index[pos], df.columns[s], mean, sd, q)
