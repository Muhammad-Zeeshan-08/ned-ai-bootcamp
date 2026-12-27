"""
One small Transformer block. Every row predicts the word to its right.

This is a helper file. Python loads it when you run the lesson below.
Run from the repository root with the Week 4 environment active.
python week4/day2/01_transformers_and_inference/bonus/04_tiny_transformer.py
"""

import torch
from torch import nn

from examples import WORDS


def encode(text):
    """Turn known words into one row of IDs. Report unfamiliar words explicitly."""
    words = text.lower().split()
    if not words or len(words) > 16:
        raise ValueError("Give the tiny model 1 to 16 words.")
    ids = []
    for word in words:
        if word not in WORDS or word == "<end>":
            raise ValueError(f"The training vocabulary has no entry for '{word}'.")
        ids.append(WORDS.index(word))
    # The outer brackets mean one sentence in this batch.
    return torch.tensor([ids])


def future_mask(length):
    """Block the words to the right of each position so answers stay hidden."""
    # Start with a square of True values. Keep only the part above the diagonal.
    square = torch.ones(length, length, dtype=torch.bool)
    return torch.triu(square, diagonal=1)


class TinyTransformer(nn.Module):
    """Use two attention heads and a small hidden layer to predict words."""

    def __init__(self):
        """Build the word and position tables, attention and output layers."""
        super().__init__()
        # One word ID selects one row of 16 learned numbers.
        self.words = nn.Embedding(len(WORDS), 16)
        # Each of our 16 available positions has its own row too.
        self.positions = nn.Embedding(16, 16)
        # PyTorch learns separate query, key and value projections inside this layer.
        self.attention = nn.MultiheadAttention(16, num_heads=2, batch_first=True)
        # Layer normalization adjusts the scale of the 16 numbers at a position.
        self.first_norm = nn.LayerNorm(16)
        # Apply the same small network to every word. First expand 16 numbers to 32.
        # ReLU (Rectified Linear Unit) replaces negatives with zero, as in Lab 0.
        # The last layer returns 16 numbers so we can add the original input again.
        self.hidden = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 16))
        self.second_norm = nn.LayerNorm(16)
        # Each of our 50 training words and the end marker needs its own score.
        self.output = nn.Linear(16, len(WORDS))

    def forward(self, ids):
        """Return raw word scores and the actual attention shares for both heads."""
        # A shape of [1, 5] means one sentence with five positions. Read its second number.
        length = ids.shape[1]
        # Each word gets 16 numbers. Add 16 more numbers describing its position.
        vectors = self.words(ids) + self.positions(torch.arange(length))

        # All three inputs come from this same sequence. Each head learns its
        # own way to compare queries with keys and mix the matching values.
        context, shares = self.attention(
            query=vectors, key=vectors, value=vectors,
            attn_mask=future_mask(length), average_attn_weights=False,
        )
        # Keep the original signal when adding context. LayerNorm puts the
        # numbers at each position on a comparable scale after each addition.
        combined = self.first_norm(vectors + context)
        result = self.second_norm(combined + self.hidden(combined))
        # One score per possible next word at every position, before softmax.
        return self.output(result), shares
