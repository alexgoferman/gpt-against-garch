"""Training vs validation loss for every checkpoint (and the zero-shot model).
每个 checkpoint（以及零样本模型）的训练 loss 和验证 loss。

The official train.py logs only the training loss, computed with random input masking (drop_prob)
as augmentation. Here both losses are computed the same way, without masking, so they can be compared:
官方 train.py 只记录训练 loss，而且训练时会随机挖空输入（数据增强）。这里两种 loss 用同一种方法、不挖空来算，可以直接比较：

    windows: context = 512 days before an origin day, label = the next PRED_LEN days (+ EOS), as in training
             窗口：起点之前 512 天作为输入，之后 PRED_LEN 天（加结束符）作为标签，和训练时一样
    loss:    mean cross-entropy over all label tokens (same objective as training)
             loss：所有标签 token 的平均交叉熵（和训练目标相同）
    "train": origins in 2006-2010 (the last 5 years of the training data) / 训练数据的最后 5 年
    "val":   origins in 2011-2015 (validation period)                     / 验证期

No sampling is involved, so top_k does not matter here. / 不涉及抽样，所以和 top_k 无关。

Example / 例子:
    python src/validation_loss.py --out results/loss_by_checkpoint.csv
"""
import argparse, glob, os, re, time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from chronos import ChronosPipeline
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "shared"))  # shared/data_utils.py
from data_utils import load_french49, VAL_START, VAL_END, TRAIN_END

p = argparse.ArgumentParser()
p.add_argument("--models", nargs="*", help="default: zero-shot + checkpoints/lr*/run-0/checkpoint-[0-9]*")
p.add_argument("--table", default="value", choices=["value", "equal"])
p.add_argument("--context", type=int, default=512)
p.add_argument("--pred_len", type=int, default=8, help="label length, as prediction_length in the training config")
p.add_argument("--every", type=int, default=5, help="one origin every k days / 每 k 天取一个起点")
p.add_argument("--batch", type=int, default=64)
p.add_argument("--out", default="results/loss_by_checkpoint.csv")
a = p.parse_args()

models = a.models or ["amazon/chronos-t5-mini"] + sorted(
    glob.glob("checkpoints/lr*/run-0/checkpoint-[0-9]*"), key=lambda s: (s.split("/")[1], int(s.split("-")[-1])))
device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

df = load_french49(a.table)
values = df.to_numpy(np.float32)


def windows(start, end):
    """All (context, label) pairs whose label lies inside [start, end]. / 标签落在这段时间内的所有窗口。"""
    pos = np.where((df.index >= start) & (df.index <= end))[0]
    origins = pos[: len(pos) - a.pred_len + 1][:: a.every]
    ctx, lab = [], []
    for j in range(values.shape[1]):
        for t in origins:
            c, y = values[t - a.context : t, j], values[t : t + a.pred_len, j]
            if np.isnan(c).all() or np.isnan(y).all():      # industry did not exist yet / 行业还不存在
                continue
            ctx.append(c); lab.append(y)
    return torch.tensor(np.stack(ctx)), torch.tensor(np.stack(lab))


SETS = {"train": windows("2006-01-01", TRAIN_END), "val": windows(VAL_START, VAL_END)}
print({k: v[0].shape[0] for k, v in SETS.items()}, "windows; device", device, flush=True)


@torch.no_grad()
def mean_loss(pipe, ctx, lab):
    tok, model = pipe.tokenizer, pipe.model.model         # T5 inside the Chronos wrapper / 包在 Chronos 里面的 T5
    # the tokenizer checks label length against its config (64 for the pretrained model); use our PRED_LEN for all
    # tokenizer 会按配置检查标签长度（预训练模型是 64），这里统一改成 PRED_LEN
    tok.config.prediction_length = a.pred_len
    total, n = 0.0, 0
    for b in range(0, len(ctx), a.batch):
        ids, mask, scale = tok.context_input_transform(ctx[b : b + a.batch])
        labels, lmask = tok.label_input_transform(lab[b : b + a.batch], scale)
        labels[lmask == 0] = -100                           # missing labels are ignored, as in training / 缺失值不计入
        out = model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=labels.to(device))
        total += F.cross_entropy(out.logits.flatten(0, 1).float(), labels.to(device).flatten(),
                                 ignore_index=-100, reduction="sum").item()
        n += int((labels != -100).sum())
    return total / n


rows = []
for m in models:
    t0 = time.time()
    pipe = ChronosPipeline.from_pretrained(m, device_map=device, torch_dtype=torch.float32)
    pipe.model.model.eval()
    hit = re.search(r"lr([^/]+)/run-\d+/checkpoint-(\d+)", m)
    row = {"model": "zero-shot" if not hit else f"lr{hit[1]}_s{hit[2]}",
           "lr": hit[1] if hit else "", "step": int(hit[2]) if hit else 0}
    row.update({f"{k}_loss": mean_loss(pipe, *v) for k, v in SETS.items()})
    rows.append(row)
    print(f"{row['model']:16s} train {row['train_loss']:.4f}  val {row['val_loss']:.4f}  ({time.time() - t0:.0f}s)", flush=True)

os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
pd.DataFrame(rows).to_csv(a.out, index=False)
print("saved", a.out)
