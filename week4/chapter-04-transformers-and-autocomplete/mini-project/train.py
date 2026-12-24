"""
Week 4, Chapter 4 Mini-project: Train a Tiny Next-Character Model
=================================================================
PROBLEM STATEMENT:
Before building LLM apps in Module 5, we want to see how next-token prediction
works from scratch by training a small neural model to predict the next
character for a ghost-text autocomplete UI.

WHAT WE ARE TRYING TO ACHIEVE:
- Split the tiny synthetic corpus into training sentences (first 8) and
  validation sentences (remaining 3).
- Train a character-level embedding + GRU model with early stopping and save
  the best validation checkpoint and learning curve for the Streamlit app.

Run from the repository root (with week4/.venv active):
  python week4/chapter-04-transformers-and-autocomplete/mini-project/train.py
"""
from pathlib import Path
import json
import random

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, TensorDataset

from model import BLOCK_SIZE, CHARS, CORPUS, TinyCharModel, make_context_pairs


HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"


def evaluate(model, loader, device):
    """Calculate average next-character loss without updating weights."""
    # Switch to evaluation mode and disable gradients for fast, read-only scoring.
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for contexts, targets in loader:
            contexts = contexts.to(device)
            targets = targets.to(device)
            # Forward pass: context IDs [B, BLOCK_SIZE] -> next-character scores [B, vocab_size].
            scores = model(contexts)
            loss = torch.nn.functional.cross_entropy(scores, targets)
            total_loss += loss.item() * targets.size(0)
            total_tokens += targets.size(0)
    return total_loss / total_tokens


def main():
    """Train on the first sentences and choose the best validation checkpoint."""
    # Fix seeds so every student gets reproducible training curves.
    random.seed(42)
    torch.manual_seed(42)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    # Split at the sentence level so validation sentences are genuinely unseen during training.
    training_sentences = CORPUS[:8]
    validation_sentences = CORPUS[8:]
    train_contexts, train_targets = make_context_pairs(training_sentences)
    validation_contexts, validation_targets = make_context_pairs(validation_sentences)

    # Wrap (context, target) tensor pairs into DataLoaders for mini-batch iteration.
    train_data = TensorDataset(train_contexts, train_targets)
    validation_data = TensorDataset(validation_contexts, validation_targets)
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    validation_loader = DataLoader(validation_data, batch_size=64)

    # Build the character model and AdamW optimizer.
    model = TinyCharModel(vocabulary_size=len(CHARS)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.0001)
    training_losses = []
    validation_losses = []
    best_validation_loss = float("inf")
    best_state = None
    patience = 4
    epochs_without_improvement = 0

    for epoch in range(40):
        model.train()
        total_loss = 0.0
        total_tokens = 0
        for contexts, targets in train_loader:
            contexts = contexts.to(device)
            targets = targets.to(device)
            # Standard 5-step PyTorch update: zero_grad -> forward -> loss -> backward -> step.
            optimizer.zero_grad()
            scores = model(contexts)
            loss = torch.nn.functional.cross_entropy(scores, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * targets.size(0)
            total_tokens += targets.size(0)

        train_loss = total_loss / total_tokens
        validation_loss = evaluate(model, validation_loader, device)
        training_losses.append(train_loss)
        validation_losses.append(validation_loss)
        print(
            f"epoch {epoch + 1}: train_loss={train_loss:.4f}, "
            f"validation_loss={validation_loss:.4f}"
        )

        # Keep a CPU snapshot of the weights whenever validation loss hits a new low.
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        # Stop early if validation loss stops improving to avoid memorizing the 8 training sentences.
        if epochs_without_improvement >= patience:
            print("Early stopping: validation loss did not improve.")
            break

    # Save weights plus vocabulary metadata so inference can recreate the exact mapping.
    checkpoint_path = ARTIFACTS / "tiny_char_model.pt"
    torch.save(
        {
            "state_dict": best_state,
            "chars": CHARS,
            "block_size": BLOCK_SIZE,
            "embedding_size": 24,
            "hidden_size": 48,
            "best_validation_loss": best_validation_loss,
            "training_sentences": len(training_sentences),
            "validation_sentences": len(validation_sentences),
        },
        checkpoint_path,
    )

    plt.figure(figsize=(7, 4))
    plt.plot(training_losses, label="Training loss")
    plt.plot(validation_losses, label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Next-character cross-entropy")
    plt.title("Tiny autocomplete learning curve")
    plt.legend()
    plt.tight_layout()
    curve_path = ARTIFACTS / "learning_curve.png"
    plt.savefig(curve_path)
    plt.close()

    configuration = {
        "seed": 42,
        "device": str(device),
        "training_sentences": len(training_sentences),
        "validation_sentences": len(validation_sentences),
        "best_validation_loss": best_validation_loss,
    }
    (ARTIFACTS / "run_config.json").write_text(
        json.dumps(configuration, indent=2), encoding="utf-8"
    )
    print("Saved checkpoint:", checkpoint_path)
    print("Saved learning curve:", curve_path)


if __name__ == "__main__":
    main()
