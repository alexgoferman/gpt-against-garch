"""Step 5. Train with AdamW, following the class's train_gpu.py.

Writes to <run>/:  losses.csv, samples.txt (a sampled 20-day path at each check), best.pt (lowest
validation loss), checkpoint.pt (latest state: the same call continues from it), summary.json.
"""
import csv
import json
import shutil
import time

import numpy as np
import torch
from torch.nn import functional as F

from . import plots, step_sizes
from .batches import IGNORE
from .tiny_model import build


@torch.no_grad()
def validation_loss(model, val, log_width, device, batch=64):
    """Token cross-entropy on the fixed validation windows, and the continuous NLL (CE + log bin width)."""
    model.eval()
    x, y, rows = val
    ce_sum, nll_sum, n = 0.0, 0.0, 0
    for i in range(0, len(x), batch):
        xb, yb = x[i:i + batch].to(device), y[i:i + batch].to(device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(xb)
        ce = F.cross_entropy(logits.float().transpose(1, 2), yb, ignore_index=IGNORE, reduction="none")
        counts = (yb != IGNORE).float()
        lw = torch.tensor(log_width[rows[i:i + batch]], device=device, dtype=torch.float32)[:, None]
        ce_sum += (ce * counts).sum().item(); nll_sum += ((ce + lw) * counts).sum().item(); n += counts.sum().item()
    model.train()
    return ce_sum / n, nll_sum / n


@torch.no_grad()
def sample(model, context_ids, first_bin, new_days=20, seed=0):
    """Continue a return series day by day (the 'story' check): only bin tokens may be drawn."""
    model.eval()
    picker = torch.Generator().manual_seed(seed)
    device = next(model.parameters()).device
    ids = list(context_ids)
    C = model.settings["context"]
    for _ in range(new_days):
        logits = model(torch.tensor([ids[-C:]], device=device))[0, -1].float().cpu()
        logits[:first_bin] = -float("inf")
        ids.append(first_bin + torch.multinomial(F.softmax(logits[first_bin:], -1), 1, generator=picker).item())
    model.train()
    return ids[len(context_ids):]


def save_model(model, path):
    torch.save({"model": model.state_dict(), "settings": model.settings}, path)


def load_model(path, device="cpu"):
    saved = torch.load(path, map_location=device, weights_only=False)
    model = build(saved["settings"])
    model.load_state_dict(saved["model"])
    return model.to(device)


def gap_of(val, training, reference):
    """How far validation has pulled away from training, relative to one of them."""
    return (val - training) / (training if reference == "train" else val)


def train(model, windows, val, log_width, run, peak, steps, t, device, early_stop=True, sample_from=None,
          first_bin=None):
    """t: the `train` block of config.yaml. Returns a summary dict.

    stop "gap":      the stopping point is the first check where validation is `gap` (12%) above training
                     (validation flat, training still falling). Training then runs `extra` (50%) more steps so
                     the plot shows why that point was chosen. best.pt = that checkpoint (select: gap) or the
                     lowest-validation one (select: lowest_val); both are saved.
    stop "patience": stop after `patience` checks without validation improvement; best.pt = lowest validation.
    `steps` is the cap. early_stop=False runs to the cap."""
    run.mkdir(parents=True, exist_ok=True)
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=peak, betas=tuple(t["betas"]), weight_decay=t["weight_decay"])
    state = dict(step=0, lowest=float("inf"), lowest_step=0, lowest_nll=float("nan"), bad=0,
                 gap_step=None, gap_val=None, gap_nll=None, stop_at=steps)
    checkpoint = run / "checkpoint.pt"
    if checkpoint.exists():                                          # continue where the run stopped
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(saved["model"]); optimizer.load_state_dict(saved["optimizer"])
        state.update(saved["state"])
        print(f"Continuing from step {state['step']:,} of {steps:,}.")
    step = state["step"]
    rng = np.random.default_rng(t["seed"] + step)
    schedule = step_sizes.wsd if t["schedule"] == "wsd" else step_sizes.cosine
    start, recent = time.time(), []

    with open(run / "losses.csv", "a", newline="") as loss_file, open(run / "samples.txt", "a") as sample_file:
        losses = csv.writer(loss_file)
        if loss_file.tell() == 0:
            losses.writerow(["step", "learning_rate", "training_loss", "validation_loss", "validation_nll"])
        while step < steps:
            step += 1
            for group in optimizer.param_groups:
                group["lr"] = schedule(step, steps, peak, t["warmup"])
            inputs, targets = (v.to(device) for v in windows.get_batch(t["batch"], rng))
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = model(inputs)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), targets.reshape(-1), ignore_index=IGNORE)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            recent.append(loss.item())

            if step % t["every"] == 0 or step == steps:
                val_ce, val_nll = validation_loss(model, val, log_width, device)
                training = np.mean(recent)
                gap = gap_of(val_ce, training, t["gap_reference"])
                losses.writerow([step, optimizer.param_groups[0]["lr"], training, val_ce, val_nll]); loss_file.flush()
                print(f"step {step:,}  training {training:.4f}  validation {val_ce:.4f}  gap {gap:+.1%}", flush=True)
                recent = []
                if sample_from is not None:
                    sample_file.write(f"step {step}: {sample(model, sample_from, first_bin)}\n"); sample_file.flush()
                if val_ce < state["lowest"] - t["min_delta"]:
                    state.update(lowest=val_ce, lowest_step=step, lowest_nll=val_nll, bad=0)
                    save_model(model, run / "lowest_val.pt")
                else:
                    state["bad"] += 1
                if state["gap_step"] is None and gap >= t["gap"]:              # validation flat, training still falling
                    state.update(gap_step=step, gap_val=val_ce, gap_nll=val_nll,
                                 stop_at=min(steps, int(np.ceil(step * (1 + t["extra"]) / t["every"]) * t["every"])))
                    save_model(model, run / "gap.pt")
                    print(f"Gap reached {t['gap']:.0%} at step {step:,}; continuing to step {state['stop_at']:,} for the plot.")
                state["step"] = step
                torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "state": state}, checkpoint)
                if early_stop and t["stop"] == "gap" and state["gap_step"] is not None and step >= state["stop_at"]:
                    break
                if early_stop and t["stop"] == "patience" and t["patience"] and state["bad"] >= t["patience"]:
                    print(f"Early stop at step {step:,}: no validation improvement in {state['bad']} checks.")
                    break

    # the model kept as best.pt
    use_gap = t["stop"] == "gap" and t["select"] == "gap" and state["gap_step"] is not None
    shutil.copyfile(run / ("gap.pt" if use_gap else "lowest_val.pt"), run / "best.pt")
    s = model.settings
    summary = dict(N=model.learned_numbers(), width=s["width"], blocks=s["blocks"], V=s["vocabulary_size"], peak=peak,
                   steps=step, selected="gap" if use_gap else "lowest_val",
                   best_step=state["gap_step"] if use_gap else state["lowest_step"],
                   val_loss=state["gap_val"] if use_gap else state["lowest"],
                   val_nll=state["gap_nll"] if use_gap else state["lowest_nll"],
                   gap_step=state["gap_step"], lowest_step=state["lowest_step"], lowest_val=state["lowest"],
                   D=windows.tokens, tokens_seen=step * t["batch"] * s["context"], seconds=time.time() - start)
    (run / "summary.json").write_text(json.dumps(summary, indent=1))
    plots.training_curve(run / "losses.csv", summary, t["gap"], t["gap_reference"], run / "losses.png")
    return summary


def done(run):
    """Summary of a finished run, or None (lets a notebook skip runs that are already done)."""
    p = run / "summary.json"
    return json.loads(p.read_text()) if p.exists() else None
