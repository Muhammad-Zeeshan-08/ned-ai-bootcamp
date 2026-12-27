"""
Prediction rules for the editor. Training stays in separate scripts.

This is a helper file. Python loads it when you run the lesson below.
Run from the repository root with the Week 4 environment active.
python -m streamlit run week4/day2/01_transformers_and_inference/web/app.py
"""

from collections import Counter
from pathlib import Path

import torch

from examples import TRAIN, WORDS
from model import BLOCK_SIZE, CHARS, ITOS, STOI, TinyCharModel
from transformer import TinyTransformer, encode

ARTIFACTS = Path(__file__).parent / "artifacts"


def prefix_completion(text):
    """Copy the rest of the first matching training sentence."""
    for sentence in TRAIN:
        if text and sentence.startswith(text.lower()) and len(sentence) > len(text):
            return sentence[len(text):]
    return ""


def followers(text, characters=False):
    """Count the training words or characters that followed the last unit."""
    counts = Counter()
    units = text.lower().split()
    if characters:
        units = list(text.lower())
    if not units:
        return counts
    for sentence in TRAIN:
        row = sentence.split()
        if characters:
            row = list(sentence)
        for index in range(len(row) - 1):
            if row[index] == units[-1]:
                counts[row[index + 1]] += 1
    return counts


def load_local(name):
    """Restore the checkpoint with the same vocabulary used in training."""
    checkpoint = torch.load(ARTIFACTS / name, map_location="cpu", weights_only=True)
    if name == "word_transformer.pt":
        if checkpoint["words"] != WORDS:
            raise ValueError("Vocabulary changed. Run train_transformer.py again.")
        model = TinyTransformer()
        model.load_state_dict(checkpoint["weights"])
    else:
        if checkpoint["chars"] != CHARS or checkpoint["block_size"] != BLOCK_SIZE:
            raise ValueError("Character mapping changed. Run train.py again.")
        model = TinyCharModel(len(CHARS))
        model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def word_prediction(text, model, temperature, sample):
    """Return one suggested word, its distribution and the actual attention rows."""
    ids = encode(text)
    with torch.inference_mode():
        scores, heads = model(ids)
    # The last position scores the next word. Use raw scores for greedy decoding.
    scores = scores[0, -1]
    if sample:
        scores = scores / temperature
    probabilities = torch.softmax(scores, dim=0)
    if sample:
        choice = torch.multinomial(probabilities, 1).item()
    else:
        choice = probabilities.argmax().item()
    word = WORDS[choice]
    return word, probabilities, heads[0]


def character_completion(text, model, temperature):
    """Generate one character at a time from the optional recurrent model."""
    if any(letter not in STOI for letter in text.lower()):
        raise ValueError("Use only the letters and spaces in the training sentences.")
    context = [STOI[letter] for letter in text.lower()]
    result = ""
    for step in range(28):
        # Match the left padding used during training for short prefixes.
        window = ([STOI[" "]] * BLOCK_SIZE + context)[-BLOCK_SIZE:]
        with torch.inference_mode():
            scores = model(torch.tensor([window]))[0]
        probabilities = torch.softmax(scores / temperature, dim=0)
        next_id = torch.multinomial(probabilities, 1).item()
        if ITOS[next_id] == "\n":
            break
        result += ITOS[next_id]
        context.append(next_id)
    return result
