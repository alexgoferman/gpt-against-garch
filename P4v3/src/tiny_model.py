"""Step 1c. The model: the class's tiny_model.py, with the sizes as arguments instead of globals.

Embeddings: token_table (V x d) + position_table (context x d). Then `blocks` Transformer blocks.
The output layer shares the token table, so N ~ 12 * blocks * d^2 + V * d (the count in the notes).
"""
import torch
from torch import nn


class Block(nn.Module):
    """One Transformer block: days share information, then each one is updated."""

    def __init__(self, width, heads, dropout=0.0):
        super().__init__()
        self.norm_1 = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.norm_2 = nn.LayerNorm(width)
        self.feed_forward = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width),
                                          nn.Dropout(dropout))

    def forward(self, grid):
        # True above the diagonal: a day may not look at later days.
        length = grid.shape[1]
        mask = torch.triu(torch.ones(length, length, dtype=torch.bool, device=grid.device), 1)
        normed = self.norm_1(grid)
        attended, _ = self.attention(normed, normed, normed, attn_mask=mask, need_weights=False)
        grid = grid + attended
        return grid + self.feed_forward(self.norm_2(grid))


class TinyModel(nn.Module):
    def __init__(self, vocabulary_size, width, blocks, heads, context, dropout=0.0):
        super().__init__()
        self.settings = dict(vocabulary_size=vocabulary_size, width=width, blocks=blocks, heads=heads,
                             context=context, dropout=dropout)
        self.token_table = nn.Embedding(vocabulary_size, width)       # the embedding matrix
        self.position_table = nn.Embedding(context, width)            # the position embedding matrix
        self.blocks = nn.Sequential(*[Block(width, heads, dropout) for _ in range(blocks)])
        self.final_norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, vocabulary_size, bias=False)
        self.output.weight = self.token_table.weight                  # one table for input and output
        nn.init.normal_(self.token_table.weight, std=0.02)
        nn.init.normal_(self.position_table.weight, std=0.02)

    def forward(self, ids, last=None):
        positions = torch.arange(ids.shape[1], device=ids.device)
        grid = self.token_table(ids) + self.position_table(positions)  # embeddings: token + position
        grid = self.blocks(grid)
        if last:                                                       # forecasting / SFT score only the last positions
            grid = grid[:, -last:]
        return self.output(self.final_norm(grid))                      # one score per token, per position

    def learned_numbers(self):
        return sum(p.numel() for p in self.parameters())


def build(settings):
    return TinyModel(**settings)


def heads_for(width):
    """Notes: heads = d/64 (at least 1)."""
    return max(1, width // 64)
