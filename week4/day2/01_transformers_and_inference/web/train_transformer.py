"""
Problem statement
Can a small model learn to suggest the next word using the earlier words?
Train on our invented sentences. Save the version with the lowest loss on
the separate validation sentences for lessons 02 and 03 and the Streamlit app.

This runs on the CPU and writes web/artifacts/word_transformer.pt.

Run from the repository root with the Week 4 environment active.
python week4/day2/01_transformers_and_inference/web/train_transformer.py
"""

from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from examples import TRAIN, VALIDATION, WORDS
from transformer import TinyTransformer, encode

CHECKPOINT = Path(__file__).parent / "artifacts" / "word_transformer.pt"


def make_batch(sentences):
    """Pair each word with its next word. Use an end marker after the last word."""
    inputs = []
    answers = []
    for sentence in sentences:
        ids = encode(sentence)[0]
        inputs.append(ids)
        answers.append(torch.tensor(ids[1:].tolist() + [WORDS.index("<end>")]))
    # Fill short rows on the right. Earlier words cannot see the filler because
    # of the causal mask. The loss ignores every filler answer marked -100.
    return (pad_sequence(inputs, batch_first=True),
            pad_sequence(answers, batch_first=True, padding_value=-100))


def show_machine_row(model, updates):
    """Check the first two numbers from lesson 02 while the real model trains."""
    # Use the same ID every time. Only the numbers stored in its row can change.
    machine_id = WORDS.index("machine")
    row = model.words.weight[machine_id]
    # Round only the two numbers shown in class. Training uses all 16 numbers.
    pair = [round(row[0].item(), 4), round(row[1].item(), 4)]
    print("Updates:", updates, "| machine ID:", machine_id, "| first two numbers:", pair)


def train():
    """Repeat the familiar five training steps and keep the lowest validation loss."""
    torch.manual_seed(42)
    torch.set_num_threads(1)
    train_ids, answers = make_batch(TRAIN)
    val_ids, val_answers = make_batch(VALIDATION)
    model = TinyTransformer()
    show_machine_row(model, 0)  # Random starting row, before any training.
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    # Cross-entropy compares each row of raw scores with the correct word ID.
    loss_function = nn.CrossEntropyLoss(ignore_index=-100)
    best = float("inf")
    CHECKPOINT.parent.mkdir(exist_ok=True)
    for epoch in range(1, 61):
        model.train()
        optimizer.zero_grad()
        scores, shares = model(train_ids)
        # Flatten the batch and position axes to get one row per prediction.
        loss = loss_function(scores.flatten(0, 1), answers.flatten())
        loss.backward()
        optimizer.step()
        # Our whole training set fits in one batch, so each epoch has one update.
        if epoch == 1 or epoch == 31:
            show_machine_row(model, epoch)

        # Measure both splits with the same updated weights. Never learn from validation.
        model.eval()
        with torch.no_grad():
            scores, shares = model(train_ids)
            training = loss_function(scores.flatten(0, 1), answers.flatten())
            scores, shares = model(val_ids)
            validation = loss_function(scores.flatten(0, 1), val_answers.flatten())
        if epoch == 1 or epoch % 10 == 0:
            print(f"Epoch {epoch}  train {training.item():.3f}  validation {validation.item():.3f}")
        if validation.item() < best:
            best = validation.item()
            torch.save({"weights": model.state_dict(), "words": WORDS,
                        "epoch": epoch, "validation_loss": best}, CHECKPOINT)
    print("Saved best model:", CHECKPOINT)


# Run the lesson. Put a # before a call to skip that demonstration.
train()
