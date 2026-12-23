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

CHARS = sorted(set("\n".join(CORPUS).lower() + "\n"))
STOI = {character: index for index, character in enumerate(CHARS)}
ITOS = {index: character for character, index in STOI.items()}
BLOCK_SIZE = 24


class TinyCharModel(nn.Module):
    """Predict the next character from a fixed-size context window."""

    def __init__(self, vocabulary_size: int):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, 24)
        self.recurrent = nn.GRU(input_size=24, hidden_size=48, batch_first=True)
        self.output = nn.Linear(48, vocabulary_size)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Return one score per possible next character."""
        embedded = self.embedding(token_ids)
        sequence_output, _ = self.recurrent(embedded)
        return self.output(sequence_output[:, -1, :])


def make_context_pairs(sentences):
    """Create fixed-length context windows and their next-character targets."""
    contexts = []
    targets = []
    for sentence in sentences:
        padded = (" " * BLOCK_SIZE) + sentence.lower() + "\n"
        for position in range(BLOCK_SIZE, len(padded)):
            context = padded[position - BLOCK_SIZE : position]
            target = padded[position]
            contexts.append([STOI[character] for character in context])
            targets.append(STOI[target])
    return (
        torch.tensor(contexts, dtype=torch.long),
        torch.tensor(targets, dtype=torch.long),
    )
