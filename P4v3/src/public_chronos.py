"""Public amazon/chronos-t5 (guideline part a, no training): same rolling 1-day forecasts, exact quantiles."""
import numpy as np
import torch
from chronos import ChronosPipeline

from .forecast import contexts, exact_summary, target_rows
from .forecast_format import make_table


def load_pipeline(size, dev):
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    return ChronosPipeline.from_pretrained(f"amazon/chronos-t5-{size}", device_map=dev, dtype=dtype)


@torch.no_grad()
def forecast(pipe, df, lo, hi, bs, top_k=0, context=512):
    tok, m = pipe.tokenizer, pipe.model.model
    n_sp = tok.config.n_special_tokens
    idx = torch.clamp(torch.arange(tok.config.n_tokens) - n_sp - 1, 0, len(tok.centers) - 1)
    values = tok.centers[idx].double().numpy()[n_sp:]                     # value tokens only, ascending
    pos, s = target_rows(df, lo, hi)
    arr = df.to_numpy(np.float32).T
    out = []
    for i in range(0, len(pos), bs):
        ctx = torch.from_numpy(contexts(arr, pos[i:i + bs], s[i:i + bs], context, np.nan))
        ids, mask, scale = tok.context_input_transform(ctx)               # Chronos's own mean scaling
        start = torch.full((len(ids), 1), m.config.decoder_start_token_id, device=m.device)
        logits = m(input_ids=ids.to(m.device), attention_mask=mask.to(m.device),
                   decoder_input_ids=start).logits[:, -1].float()[:, n_sp:]
        if top_k:
            logits[logits < logits.topk(top_k, -1).values[:, -1:]] = -float("inf")
        probs = torch.softmax(logits, -1).double().cpu().numpy()
        out.append(exact_summary(probs, np.outer(scale.double().numpy(), values)))
        if (i // bs) % 50 == 0:
            print(f"  {min(i + bs, len(pos)):,}/{len(pos):,}", flush=True)
    mean, sd, q = (np.concatenate(x) for x in zip(*out))
    return make_table(df.index[pos], df.columns[s], mean, sd, q)
