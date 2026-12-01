"""get_batch for returns: windows of days inside one industry (never across industries or splits)."""
import numpy as np
import torch

from .tokenizer import MISSING

IGNORE = -100                                                          # targets that don't count in the loss


class Windows:
    """All windows of context+1 days that end on or before `last_day` (and start on or after `first_day`)."""

    def __init__(self, ids, dates, context, last_day, first_day=None, industries=None, min_observed=0.5):
        self.ids, self.context = ids, context
        lo = 0 if first_day is None else int(np.searchsorted(dates, np.datetime64(first_day)))
        hi = int(np.searchsorted(dates, np.datetime64(last_day), side="right"))
        industries = np.arange(ids.shape[0]) if industries is None else np.asarray(industries)
        observed = ids != MISSING
        running = np.concatenate([np.zeros((len(ids), 1), np.int64), np.cumsum(observed, 1)], 1)
        starts = np.arange(lo, hi - context)
        pairs = []
        for s in industries:
            ok = running[s, starts + context + 1] - running[s, starts] >= min_observed * (context + 1)
            pairs.append(np.stack([np.full(ok.sum(), s), starts[ok]], 1))
        self.pairs = np.concatenate(pairs)
        self.tokens = int(observed[industries, lo:hi].sum())         # D: the training tokens

    def get_batch(self, batch, rng):
        """Random windows. The target is always the next day."""
        s, t = self.pairs[rng.integers(len(self.pairs), size=batch)].T
        w = torch.from_numpy(self.ids[s[:, None], t[:, None] + np.arange(self.context + 1)])
        targets = w[:, 1:].clone()
        targets[targets == MISSING] = IGNORE
        return w[:, :-1], targets


def validation_windows(ids, dates, context, first_day, last_day):
    """Fixed validation set: tiles every context/2 days, scoring each validation day once (>= context/2 history)."""
    lo = int(np.searchsorted(dates, np.datetime64(first_day)))
    hi = int(np.searchsorted(dates, np.datetime64(last_day), side="right"))
    half, xs, ys, rows = context // 2, [], [], []
    for s in range(ids.shape[0]):
        for end in range(hi, lo, -half):                              # window = days [end-context-1, end)
            days = np.arange(end - context - 1, end)
            w = np.where(days >= 0, ids[s, np.clip(days, 0, None)], MISSING)
            y = w[1:].copy()
            y[(days[1:] < max(lo, end - half)) | (y == MISSING)] = IGNORE
            if (y != IGNORE).any():
                xs.append(w[:-1]); ys.append(y); rows.append(s)
    return torch.tensor(np.array(xs)), torch.tensor(np.array(ys)), np.array(rows)
