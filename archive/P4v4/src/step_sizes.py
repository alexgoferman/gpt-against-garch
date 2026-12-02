"""Step 2. Learning-rate schedules (as in step_sizes.ipynb) and the choice of the peak."""
import math

import numpy as np


def cosine(step, steps, peak, warmup):
    """Rise from 0, then fall along a cosine curve to a tenth of the peak."""
    if step < warmup:
        return peak * step / warmup
    low = peak / 10
    progress = min(1.0, (step - warmup) / max(1, steps - warmup))
    return low + 0.5 * (peak - low) * (1 + math.cos(math.pi * progress))


def wsd(step, steps, peak, warmup, decay=0.2):
    """Rise, stay flat, and fall (to a tenth) only in the last 20%."""
    if step < warmup:
        return peak * step / warmup
    start = (1 - decay) * steps
    if step < start:
        return peak
    return peak - (peak - peak / 10) * (step - start) / (steps - start)


def choose_peak(results, close=0.002):
    """Keep the lowest validation loss of each run; if another peak is within `close`, take the smaller."""
    loss = lambda r: r.get("lowest_val", r["val_loss"])          # each run's lowest, whatever checkpoint it kept
    best = min(loss(r) for r in results)
    return min(r["peak"] for r in results if loss(r) <= best + close)


def peak_for(N, picks):
    """Bigger models need smaller steps: interpolate log(peak) in log(N) between the swept sizes."""
    pts = sorted((p["N"], p["peak"]) for p in picks)
    if len(pts) == 1:
        return pts[0][1]
    (n1, l1), (n2, l2) = pts[0], pts[-1]
    w = np.clip((math.log(N) - math.log(n1)) / (math.log(n2) - math.log(n1)), 0, 1)
    return float(math.exp(math.log(l1) + w * (math.log(l2) - math.log(l1))))
