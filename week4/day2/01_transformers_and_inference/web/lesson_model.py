"""
Shared access to the saved autocomplete model. The lessons call these functions.

Run from the repository root with the Week 4 environment active.
python week4/day2/01_transformers_and_inference/02_embeddings.py
"""

import sys
from pathlib import Path

import torch

# Streamlit runs in web. Make those same local modules available to the two
# standalone lessons so the editor and the terminal use exactly the same model.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from engines import ARTIFACTS, load_local, word_prediction


def load_editor():
    """Read the trained word model from disk without changing its weights."""
    # A new copy of the course needs one preparation step before lessons 02 and 03.
    if not (ARTIFACTS / "word_transformer.pt").exists():
        print("Prepare the model once, then run this lesson again.")
        raise SystemExit("python week4/day2/01_transformers_and_inference/web/train_transformer.py")
    return load_local("word_transformer.pt")


def lookup_embedding(model, token_id):
    """Get the learned numbers for one ID from the model's word table."""
    # Read the row without starting a training calculation.
    with torch.inference_mode():
        return model.words(torch.tensor(token_id)).tolist()


def suggest_next_word(model, sentence):
    """Choose the most likely next word, just like the editor with sampling off."""
    # The editor also provides detailed scores and attention. Keep the lesson
    # focused on the chosen word and the probability the model gave that word.
    word, probabilities, heads = word_prediction(sentence, model, temperature=1.0, sample=False)
    return word, probabilities.max().item()
