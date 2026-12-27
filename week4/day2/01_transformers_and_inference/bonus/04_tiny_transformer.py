"""
Problem statement
Do earlier words change what the model suggests after "machine"?
Compare the words each attention head focuses on. Then compare the
three most likely next words for each sentence.

To use trained weights, run this once from the repository root.
python week4/day2/01_transformers_and_inference/web/train_transformer.py
Without a saved model, this lesson shows random starting weights.

Run from the repository root with the Week 4 environment active.
python week4/day2/01_transformers_and_inference/bonus/04_tiny_transformer.py
"""

import sys
from pathlib import Path

import torch

# Use the very same local files as Streamlit when running this standalone lesson.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "web"))
from examples import REPAIR, STUDY, WORDS
from transformer import TinyTransformer, encode, future_mask


def demo_1():
    """Read the mask as a table. Each 1 hides a future word."""
    print("i am interested in machine")
    print(future_mask(5).int())


def demo_2():
    """Inspect two predictions. Use a saved model if training has finished."""
    torch.manual_seed(42)
    # Start with the model's structure. Training saves the learned numbers separately.
    model = TinyTransformer()
    path = Path(__file__).resolve().parents[1] / "web" / "artifacts" / "word_transformer.pt"
    if path.exists():
        # A checkpoint is the saved state of a model. Read it on the CPU.
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        # Each ID must refer to the same word it meant during training.
        if checkpoint["words"] != WORDS:
            raise ValueError("Vocabulary changed. Run python week4/day2/01_transformers_and_inference/web/train_transformer.py again.")
        model.load_state_dict(checkpoint["weights"])
        print("Loaded epoch", checkpoint["epoch"])
    else:
        print("Random starting weights. To train, run this from the repository root.")
        print("python week4/day2/01_transformers_and_inference/web/train_transformer.py")

    # Switch to prediction mode. We are checking the model, so no training is needed.
    model.eval()
    for prompt in [STUDY, REPAIR]:
        ids = encode(prompt)
        with torch.no_grad():
            scores, shares = model(ids)
        print(prompt, ids.tolist(), scores.shape)
        # Select sentence zero and the final position. Show both heads separately.
        print("Attention to earlier words and itself:", shares[0, :, -1, :])
        # Convert the last position's scores into a probability for each word.
        probabilities = torch.softmax(scores[0, -1], dim=0)
        # topk returns both the three highest probabilities and their word IDs.
        amounts, indices = probabilities.topk(3)
        for amount, index in zip(amounts, indices):
            print(WORDS[index.item()], round(amount.item() * 100, 1), "%")


# Run the lesson. Put a # before a call to skip that demonstration.
demo_1()
demo_2()
