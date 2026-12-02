"""Step 7. Supervised fine-tuning, following 1_base_to_chat and 2_sft_and_cot.

Each example is a "forecast template":   [past days] <forecast> answer
  answers only:     answer = tomorrow's return token
  worked solution:  answer = <vol k> (volatility level of the next 5 days), then tomorrow's return token
Only the answer counts in the loss (labels IGNORE elsewhere), as with the assistant's words in a chat.
"""
import csv
import json
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from .batches import IGNORE
from .tokenizer import FORECAST, MISSING


class Examples:
    """Forecast examples for answer days in [first_day, last_day]; built batch by batch to save memory."""

    def __init__(self, ids, vol_ids, dates, context, first_day, last_day, with_steps, vol_days=5, stride=1):
        lo = int(np.searchsorted(dates, np.datetime64(first_day)))
        hi = int(np.searchsorted(dates, np.datetime64(last_day), side="right")) - (vol_days - 1)  # vol stays inside
        days = np.arange(lo, hi, stride)
        s, t = np.nonzero((ids[:, days] != MISSING) & (vol_ids[:, days] != MISSING))
        self.pairs = np.stack([s, days[t]], 1)
        self.ids, self.vol_ids, self.context, self.with_steps = ids, vol_ids, context, with_steps

    def __len__(self):
        return len(self.pairs)

    def batch(self, rows):
        s, t = self.pairs[rows].T
        m = 2 if self.with_steps else 1
        L = self.context - m
        idx = t[:, None] - L + np.arange(L)
        past = np.where(idx >= 0, self.ids[s[:, None], np.clip(idx, 0, None)], MISSING)
        parts = [past, np.full((len(s), 1), FORECAST)] + ([self.vol_ids[s, t][:, None]] if self.with_steps else [])
        x = np.concatenate(parts, 1)
        y = np.full(x.shape, IGNORE)                                          # only the answer counts
        y[:, -1] = self.ids[s, t]                                             # last input -> tomorrow
        if self.with_steps:
            y[:, -2] = self.vol_ids[s, t]                                     # <forecast> -> <vol k>
        return torch.from_numpy(x), torch.from_numpy(y)


def learning_rate(step, steps, peak, warmup=50):
    """As in 2_sft_and_cot: warmup, then cosine decay to a tenth of the peak."""
    progress = step / steps
    return peak * min(1, (step + 1) / warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


@torch.no_grad()
def held_out_loss(model, examples, device, batch=256):
    model.eval()
    total, n = 0.0, 0
    for i in range(0, len(examples), batch):
        x, y = (v.to(device) for v in examples.batch(np.arange(i, min(i + batch, len(examples)))))
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(x, last=2)                                  # only the answer positions count
        total += F.cross_entropy(logits.float().transpose(1, 2), y[:, -2:], ignore_index=IGNORE, reduction="sum").item()
        n += (y != IGNORE).sum().item()
    model.train()
    return total / n


def fine_tune(model, train_ex, val_ex, run, s, device):
    """s: the `sft` block of config.yaml. One pass (or `epochs`), small peak, keep the best held-out loss."""
    run.mkdir(parents=True, exist_ok=True)
    model = model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), weight_decay=0.0)
    order = np.concatenate([np.random.default_rng(e).permutation(len(train_ex)) for e in range(s["epochs"])])
    steps = len(order) // s["batch"]
    log = {"before": held_out_loss(model, val_ex, device), "steps": []}
    best, start, recent = log["before"], time.time(), []
    torch.save({"model": model.state_dict(), "settings": model.settings}, run / "best.pt")
    print(f"held-out loss before: {best:.4f}   {steps:,} steps")
    with open(run / "losses.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "training_loss", "held_out_loss"])
        for step in range(steps):
            optimizer.param_groups[0]["lr"] = learning_rate(step, steps, s["peak"], s["warmup"])
            x, y = (v.to(device) for v in train_ex.batch(order[step * s["batch"]:(step + 1) * s["batch"]]))
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = model(x, last=2)
            loss = F.cross_entropy(logits.float().transpose(1, 2), y[:, -2:], ignore_index=IGNORE)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            recent.append(loss.item())
            if (step + 1) % s["every"] == 0 or step == steps - 1:
                held = held_out_loss(model, val_ex, device)
                writer.writerow([step + 1, np.mean(recent), held]); f.flush()
                log["steps"].append([step + 1, float(np.mean(recent)), held])
                print(f"step {step + 1:5d}   training {np.mean(recent):.4f}   held-out {held:.4f}   {time.time() - start:4.0f} s")
                recent = []
                if held < best:
                    best = held
                    torch.save({"model": model.state_dict(), "settings": model.settings}, run / "best.pt")
    log["after"] = best
    (run / "log.json").write_text(json.dumps(log, indent=1))
    return log
