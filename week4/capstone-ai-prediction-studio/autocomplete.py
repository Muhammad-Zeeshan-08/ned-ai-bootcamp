"""AI Prediction Studio · Text inference starter.

The autocomplete extension reuses the Chapter 4 tiny character model.
The user must explicitly accept a suggestion; never overwrite typed text.
"""
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_PATH = ROOT / "week4/chapter-04-transformers-and-autocomplete/mini-project/artifacts/tiny_char_model.pt"
CORPUS = [
    "machine learning helps people solve problems",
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
CHARACTERS = sorted(set("\n".join(CORPUS).lower() + "\n"))
CHAR_TO_ID = {character: index for index, character in enumerate(CHARACTERS)}
ID_TO_CHAR = {index: character for character, index in CHAR_TO_ID.items()}


class TinyCharModel(nn.Module):
    """Match the Chapter 4 model architecture for loading its checkpoint."""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(len(CHARACTERS), 24)
        self.recurrent = nn.GRU(24, 48, batch_first=True)
        self.output = nn.Linear(48, len(CHARACTERS))

    def forward(self, token_ids):
        """Return scores for the next character."""
        sequence_output, _ = self.recurrent(self.embedding(token_ids))
        return self.output(sequence_output[:, -1, :])


def validate_prompt(prompt: str) -> bool:
    """Reject empty or excessively long prompts before inference."""
    return isinstance(prompt, str) and 1 <= len(prompt.strip()) <= 200


def load_autocomplete_model():
    """Load the trained Chapter 4 model checkpoint."""
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}. Train Chapter 4 first."
        )

    # TODO 1: Load with map_location="cpu" and weights_only=True.
    # TODO 2: Verify the saved character vocabulary matches CHARACTERS.
    # TODO 3: Create TinyCharModel, load state_dict, call eval(), and return it.
    raise NotImplementedError("Complete TODOs 1 to 3 in autocomplete.py.")


def suggest_text(prompt: str, model, max_characters: int = 28) -> str:
    """Generate a short continuation from the user's current prefix."""
    if not validate_prompt(prompt):
        raise ValueError("Enter between 1 and 200 characters.")

    # TODO 4: Convert known characters to IDs and use the last 24 IDs as context.
    # Predict one next character at a time with torch.no_grad(), append its ID,
    # and stop at newline or max_characters. Return only the continuation.
    raise NotImplementedError("Complete TODO 4 in autocomplete.py.")
