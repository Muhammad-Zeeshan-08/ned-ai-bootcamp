"""
Week 4, Chapter 4, Lesson 6: Pretrained Transformer Inference
============================================================
Install the optional packages:
  python -m pip install -r week4/requirements-transformers.txt

Run:
  python week4/chapter-04-transformers-and-autocomplete/lessons/06_pretrained_inference.py

This lesson uses a very small pretrained causal language model. It prints
token IDs, tensor shapes and generation latency. It does not train a model.
"""
from pathlib import Path
import sys

# Add the mini-project folder so this lesson can reuse its inference helper.
mini_project_folder = (
    Path(__file__).resolve().parents[1] / "mini-project"
)
sys.path.insert(0, str(mini_project_folder))

from pretrained_inference import generate_completion, load_pretrained_model


def demo_1_pretrained_model() -> None:
    """Inspect the input and output of one pretrained-model request."""
    print("=== Demo 1: Pretrained Transformer inference ===")
    tokenizer, model, device = load_pretrained_model()
    prompt = "A neural network learns"
    encoded = tokenizer(prompt, return_tensors="pt")

    print("model device:", device)
    print("prompt:", prompt)
    print("token IDs:", encoded["input_ids"].tolist())
    print("input tensor shape:", list(encoded["input_ids"].shape))

    result = generate_completion(prompt, tokenizer, model, device)
    print("continuation:", result["continuation"])
    print("output tensor shape:", result["output_shape"])
    print("generation latency:", result["latency_ms"], "ms")


def main() -> None:
    # The first run downloads the model weights and tokenizer.
    demo_1_pretrained_model()


if __name__ == "__main__":
    main()
