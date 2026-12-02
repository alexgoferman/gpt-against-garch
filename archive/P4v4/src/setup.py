"""Shared by the notebooks: data, tokenizer and token ids in one call; device; config."""
import os
from pathlib import Path

import numpy as np

from .data import load_returns, train_data
from .tokenizer import ReturnTokenizer
from .utils import device, load_choices, load_config, out_path, save_choice, vocab_size  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]


def config():
    """config.yaml, or the file named in P4_CONFIG (used for quick test runs)."""
    return load_config(os.environ.get("P4_CONFIG", ROOT / "config.yaml"))


def is_fresh(path, made_from):
    """True if `path` exists and is newer than the checkpoint it was made from (so a re-run can skip it)."""
    return path.exists() and path.stat().st_mtime > made_from.stat().st_mtime


def record_environment(cfg):
    """Write Python, GPU and key package versions to outputs/environment.txt (used to pin requirements.txt)."""
    import importlib.metadata as md
    import platform

    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU)"
    lines = [f"python {platform.python_version()}", f"gpu {gpu}"]
    for p in ["torch", "numpy", "pandas", "scipy", "arch", "statsmodels", "transformers", "accelerate",
              "chronos-forecasting", "matplotlib", "pyyaml", "pyarrow", "joblib"]:
        try:
            lines.append(f"{p}=={md.version(p)}")
        except md.PackageNotFoundError:
            lines.append(f"{p} (not installed)")
    out_path(cfg, "environment.txt").write_text("\n".join(lines) + "\n")
    return lines


def dequantize(df, resolution, seed):
    """Returns are rounded to `resolution` (0.01%). Spread each one uniformly within its rounding interval,
    so bins narrower than the rounding are not left empty (which would make the NLL look better than it is)."""
    if not resolution:
        return df
    noise = np.random.default_rng(seed).uniform(-resolution / 2, resolution / 2, df.shape)
    return df + noise                                                  # missing days stay missing


def prepare(cfg, V=None):
    """Returns df (days x industries, as published), the tokenizer (learned on <= train_end),
    ids from the dequantized returns, and vol ids (industries x days)."""
    df = load_returns(cfg)
    t = cfg["tokenizer"]
    tok = ReturnTokenizer.train(train_data(df, cfg), V or vocab_size(cfg), t["limit"], t["n_vol"], t["vol_days"])
    ids = tok.encode(dequantize(df, t.get("dequantize", 0), t.get("dequantize_seed", 0)))
    return df, tok, ids, tok.vol_tokens(df, t["vol_days"])
