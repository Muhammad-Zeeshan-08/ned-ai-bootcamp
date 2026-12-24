"""Shared model definition and tiny teaching corpus for the autocomplete project."""

import torch
from torch import nn

# This short, synthetic corpus is deliberately small enough to inspect.
# It is classroom text, not student data or a production language dataset.
CORPUS = [
    "machine learning helps people solve problems",
    "i am interested in machine learning",
    "machine vision recognises objects in images",
    "students build useful software with python",
    "neural networks learn patterns from examples",
    "attention helps a model use earlier context",
    "autocomplete predicts what may come next",
    "write code test ideas and improve the model",
    "deep learning models learn useful representations",
    "a small model can still teach a big idea",
    "practice makes difficult concepts easier to understand",
]

# Build a character vocabulary: every unique character gets a fixed integer ID.
CHARS = sorted(set("\n".join(CORPUS).lower() + "\n"))
STOI = {character: index for index, character in enumerate(CHARS)}  # string -> integer ID
ITOS = {index: character for character, index in STOI.items()}      # integer ID -> string
# The model reads the previous 24 characters to predict character 25.
BLOCK_SIZE = 24


# Inheriting from `nn.Module` gives our model PyTorch's parameter tracking, `.train()`/`.eval()`,
# and `.state_dict()` checkpoint support.
class TinyCharModel(nn.Module):
    """Predict the next character from a fixed-size context window."""

    # `__init__` (double-underscore "dunder" method) runs once when creating `TinyCharModel(...)`.
    # `self` refers to this specific model instance so we can attach layers to it.
    def __init__(self, vocabulary_size: int):
        # `super().__init__()` initializes PyTorch's parent `nn.Module` before defining layers.
        super().__init__()
        # Embedding maps each integer character ID into a learned 24-number vector.
        self.embedding = nn.Embedding(vocabulary_size, 24)
        # GRU reads the 24-character sequence left to right and builds a 48-number summary.
        self.recurrent = nn.GRU(input_size=24, hidden_size=48, batch_first=True)
        # Linear projects the final 48-number summary into one raw score per vocabulary character.
        self.output = nn.Linear(48, vocabulary_size)

    # PyTorch calls `forward()` automatically when you run `model(token_ids)`.
    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Return one score per possible next character."""
        # What goes in: token_ids with shape [batch, BLOCK_SIZE].
        embedded = self.embedding(token_ids)             # [batch, BLOCK_SIZE, 24]
        sequence_output, _ = self.recurrent(embedded)    # [batch, BLOCK_SIZE, 48]
        # Take only the last position ([:, -1, :]) to predict the single next character.
        return self.output(sequence_output[:, -1, :])    # [batch, vocabulary_size]


def make_context_pairs(sentences):
    """Create fixed-length context windows and their next-character targets."""
    contexts = []
    targets = []
    for sentence in sentences:
        # Left-pad with spaces so even the first letter of a sentence has 24 context characters.
        padded = (" " * BLOCK_SIZE) + sentence.lower() + "\n"
        for position in range(BLOCK_SIZE, len(padded)):
            context = padded[position - BLOCK_SIZE : position]
            target = padded[position]
            contexts.append([STOI[character] for character in context])
            targets.append(STOI[target])
    # torch.long (64-bit integer) is required by nn.Embedding and cross_entropy targets.
    return (
        torch.tensor(contexts, dtype=torch.long),
        torch.tensor(targets, dtype=torch.long),
    )
