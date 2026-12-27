"""
Problem statement
Does a model trained by someone else give " learning" the same chance
after "I am interested in machine" and "I turned on the machine"?
Compare the two predictions from Pythia-14M.

Install the optional packages once from the repository root.
python -m pip install -r week4/requirements-transformers.txt
The first run needs internet access to download the model.

Run from the repository root with the Week 4 environment active.
python week4/day2/01_transformers_and_inference/bonus/05_pretrained_inference.py
"""

import torch

import sys
from pathlib import Path

# This script lives in bonus. Look one folder up to find the same web
# package used by the three main lessons, even when running from the root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from web.examples import STUDY
from web.pretrained_inference import generate_completion, load_pretrained_model


def demo_1():
    """Inspect token pieces, next-token probabilities and one generated continuation."""
    # The tokenizer splits text into pieces. The model scores them on the chosen device.
    tokenizer, model, device = load_pretrained_model()
    for prompt in [STUDY, "I turned on the machine"]:
        # Pythia has its own vocabulary. Leading spaces can belong to tokens.
        ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)
        print(prompt, ids.tolist(), ids.shape)
        for token_id in ids[0]:
            print(token_id.item(), repr(tokenizer.decode([token_id.item()])))

        # Take the final position in the first sentence before any sampling.
        with torch.inference_mode():
            scores = model(ids).logits[0, -1]
            probabilities = torch.softmax(scores, dim=0)
        # Include the space before learning because we are continuing a sentence.
        learning_id = tokenizer.encode(" learning")[0]
        print("Chance of ' learning':", round(100 * probabilities[learning_id].item(), 2), "%")

        result = generate_completion(prompt, tokenizer, model, device, max_new_tokens=4)
        print("Sample:", result["continuation"])
        print("Shape including prompt:", result["output_shape"])
        print("Generation time (ms):", result["latency_ms"])


# Run the lesson. Put a # before a call to skip that demonstration.
demo_1()
