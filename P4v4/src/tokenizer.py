"""Step 1b. A tokenizer for daily returns (the counterpart of bpe.py for text).

Each day is one token, so "next token" means "next day". No BPE merges: merging two days into one
token would break that. Instead a return is divided by its industry's scale (mean |r| on <= 2010 data)
and put into one of many equal-width bins.

    id 0             <missing>    a day with no return
    id 1             <forecast>   marks "answer now" in fine-tuning (step 7)
    ids 2 .. 2+K-1   <vol0> ...   volatility levels, the "worked step" in step 7
    the rest         one id per bin
"""
import numpy as np

MISSING, FORECAST = 0, 1


class ReturnTokenizer:
    def __init__(self, vocabulary_size, limit, scales, vol_edges):
        self.n_vol = len(vol_edges) + 1
        self.first_bin = 2 + self.n_vol
        self.vocabulary_size = vocabulary_size
        self.n_bins = vocabulary_size - self.first_bin
        edges = np.linspace(-limit, limit, self.n_bins + 1)
        self.inner_edges = edges[1:-1]                     # outer bins are open-ended
        self.centers = (edges[1:] + edges[:-1]) / 2
        self.width = 2 * limit / self.n_bins
        self.scales, self.vol_edges = scales, vol_edges

    @classmethod
    def train(cls, train_df, vocabulary_size, limit, n_vol=8, vol_days=5):
        """Learn from training data only: the scale per industry and the volatility-level edges."""
        scales = train_df.abs().mean()
        vol = (train_df.abs() / scales).rolling(vol_days).mean().shift(-(vol_days - 1)).stack().dropna()
        vol_edges = np.quantile(vol, np.linspace(0, 1, n_vol + 1)[1:-1])  # equal-count levels
        return cls(vocabulary_size, limit, scales, vol_edges)

    def build_vocabulary(self):
        """Token -> id, like build_vocabulary in bpe.py."""
        names = ["<missing>", "<forecast>"] + [f"<vol{k}>" for k in range(self.n_vol)]
        names += [f"{c:+.3f}" for c in self.centers]       # a bin's name is its center (in scale units)
        return {name: i for i, name in enumerate(names)}

    def encode(self, df):
        """DataFrame of returns (days x industries) -> ids (industries x days)."""
        x = (df / self.scales[df.columns]).to_numpy().T
        ids = self.first_bin + np.searchsorted(self.inner_edges, x)
        ids[np.isnan(x)] = MISSING
        return ids.astype(np.int64)

    def decode(self, ids, series):
        """ids (n, T) -> returns in % (bin centers x scale); NaN for anything that is not a bin."""
        ids = np.asarray(ids)
        out = np.full(ids.shape, np.nan)
        ok = ids >= self.first_bin
        out[ok] = self.centers[ids[ok] - self.first_bin]
        return out * self.scales[list(series)].to_numpy()[:, None]

    def vol_tokens(self, df, vol_days=5):
        """The worked step: volatility level of days t .. t+vol_days-1, as an id (industries x days)."""
        vol = (df.abs() / self.scales[df.columns]).rolling(vol_days).mean().shift(-(vol_days - 1)).to_numpy().T
        ids = 2 + np.searchsorted(self.vol_edges, vol)
        ids[np.isnan(vol)] = MISSING
        return ids.astype(np.int64)

    def bin_values(self, series):
        """(n, n_bins) return in % of every bin, one row per industry name."""
        return np.outer(self.scales[list(series)].to_numpy(), self.centers)

    def log_width(self, series):
        """log(bin width in %): turns token cross-entropy into a continuous NLL, comparable across vocabularies."""
        return np.log(self.width * self.scales[list(series)].to_numpy())
