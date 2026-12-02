import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path=ROOT / "config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def out_path(cfg, *parts):
    p = ROOT / cfg["paths"]["out_dir"] / Path(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


# ---- decisions passed between steps (outputs/choices.json) ----
def load_choices(cfg):
    p = out_path(cfg, "choices.json")
    return json.loads(p.read_text()) if p.exists() else {}


def save_choice(cfg, key, value):
    c = load_choices(cfg)
    c[key] = value
    out_path(cfg, "choices.json").write_text(json.dumps(c, indent=2))


def vocab_size(cfg):
    return load_choices(cfg).get("vocab_size", cfg["tokenizer"]["vocab_size"])
