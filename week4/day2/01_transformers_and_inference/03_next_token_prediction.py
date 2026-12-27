"""
Class 4, Lesson 3: Next-Token Prediction with a Pretrained Model
================================================================
Install once if needed:
  python -m pip install -r week4/requirements-transformers.txt

Run from the repository root (with week4/.venv active):
  python week4/day2/01_transformers_and_inference/03_next_token_prediction.py

PLAIN-ENGLISH GLOSSARY (read before stepping through the code)
--------------------------------------------------------------
1. model.eval()
   Switches the model from training mode to prediction (inference) mode.
   During training, layers like Dropout randomly switch off neurons to prevent
   memorization. In eval mode, those training-only behaviors are turned off so
   predictions stay consistent and reliable.
   Note: eval() does NOT disable gradient tracking by itself. We pair it with
   `with torch.inference_mode():` for speed and lower memory.

2. logits
   Raw, unscaled scores returned by the model's final layer: one number for
   every token in the vocabulary (50,304 tokens in Pythia-14M).
   - Logits can be negative, zero, or any positive number (e.g. -2.4, 0.0, 9.1).
   - They do NOT add up to 1.0 (they are NOT percentages yet).
   - Higher logit means the model prefers that token more as the next piece.

3. softmax
   Converts raw logits into probabilities between 0.0 and 1.0 that add up to
   exactly 1.0 (100%), so we can compare candidates like "31.6% vs 4.3%".

4. do_sample (Greedy vs Sampling)
   - do_sample=False (greedy): always pick the #1 highest-scoring token.
     Predictable and repeatable, but can sound robotic or loop.
   - do_sample=True (sampling): roll a weighted die using the probabilities.
     More natural and varied, controlled by temperature, top_k, and top_p.

5. temperature
   Divides the logits before softmax to control randomness:
   - Low (e.g. 0.2): stretches gaps between scores so top tokens dominate
     (safer, more focused, closer to greedy).
   - 1.0: leaves the model's original probabilities unchanged.
   - High (e.g. 1.3): shrinks gaps so unlikely tokens gain more chance
     (more creative, more risk of nonsense).

6. top_k
   Keeps only the k highest-scoring tokens (for example, top_k=20) and sets
   every other token's chance to 0% before sampling. Stops rare nonsense
   tokens from sneaking in.

7. top_p (nucleus sampling)
   Sorts tokens from most to least likely, then keeps only the smallest group
   whose probabilities add up to p (for example, top_p=0.9 means 90%).
   Unlike fixed top_k, top_p adapts automatically: if the model is sure
   (e.g. 1 token at 92%), it keeps just 1 or 2 tokens; if uncertain, it keeps more.
"""
from pathlib import Path
from time import perf_counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "EleutherAI/pythia-14m"
# Use the bundled model inside this repo so students can run offline after git pull.
LOCAL_MODEL_DIR = Path(__file__).resolve().parent / "models" / "pythia-14m"
SOURCE = LOCAL_MODEL_DIR if LOCAL_MODEL_DIR.exists() else MODEL_NAME

# Load from the bundled repo folder when present (no download needed).
try:
    tokenizer = AutoTokenizer.from_pretrained(SOURCE, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        SOURCE, use_safetensors=True, local_files_only=True
    )
except OSError:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, use_safetensors=True)

# Switch to evaluation/inference mode: disables training-only randomness like Dropout.
model.eval()


def show_top_next_tokens(prompt: str, top_k: int = 5) -> None:
    """Print the top candidate next tokens and their probabilities."""
    # What goes in: a text string.
    # What happens inside: tokenizer splits text into subword IDs and builds PyTorch tensors.
    # What comes out: a dict with input_ids [batch=1, seq_len] and attention_mask [batch=1, seq_len].
    encoded = tokenizer(prompt, return_tensors="pt")

    # inference_mode() tells PyTorch we are only predicting (not training), so it skips
    # saving gradients. That makes inference faster and uses less memory.
    with torch.inference_mode():
        # Forward pass: model(**encoded) returns outputs including `.logits`.
        # `.logits` shape is [batch=1, seq_len, vocab_size=50304].
        # Indexing [0, -1] picks:
        #   0  -> the first (and only) prompt in the batch
        #  -1  -> the final token position (to predict what comes RIGHT AFTER the prompt)
        # Result: a 1D tensor of 50,304 raw scores (logits), one per possible next token.
        logits = model(**encoded).logits[0, -1]

        # Softmax turns raw logits (any real numbers) into probabilities (0.0 to 1.0)
        # that sum to 1.0 (100%). dim=-1 means "normalize across the 50,304 token scores".
        probabilities = torch.softmax(logits, dim=-1)

        # topk(5) returns the 5 largest probabilities and their matching token IDs.
        top_probs, top_ids = probabilities.topk(top_k)

    print(f"\nPrompt: {prompt!r}")
    for prob, token_id in zip(top_probs.tolist(), top_ids.tolist()):
        # tokenizer.decode([token_id]) turns an integer ID back into readable text.
        print(f"  {tokenizer.decode([token_id])!r:14s} -> {prob:.1%}")


# Compare context sensitivity plus one honest small-model failure case.
show_top_next_tokens("I am interested in machine")
show_top_next_tokens("I am repairing the machine")
show_top_next_tokens("The capital of France is")

# Now generate a short continuation one token at a time and measure CPU latency.
prompt = "I am interested in machine"
encoded = tokenizer(prompt, return_tensors="pt")
start_time = perf_counter()
with torch.inference_mode():
    # What goes in: prompt IDs + generation controls.
    # What happens inside: predicts 1 next token, appends it to the prompt, and repeats
    #                      up to max_new_tokens times (stopping early if EOS token appears).
    # What comes out: a tensor containing [prompt tokens + newly generated tokens].
    output_ids = model.generate(
        **encoded,
        max_new_tokens=12,                # Maximum number of new tokens to add
        do_sample=True,                   # True = weighted random pick; False = always #1 (greedy)
        temperature=0.8,                  # Slightly below 1.0 -> modestly focused, still varied
        top_k=20,                         # Consider only the top 20 candidate tokens each step
        top_p=0.9,                        # Within those, keep the smallest group summing to >= 90%
        pad_token_id=tokenizer.eos_token_id,  # Silence padding warning for GPT/Pythia tokenizers
    )
latency_ms = (perf_counter() - start_time) * 1000

# Slice off the original prompt length so we decode ONLY the newly generated tokens.
prompt_length = encoded["input_ids"].shape[1]
continuation = tokenizer.decode(output_ids[0, prompt_length:], skip_special_tokens=True)
print(f"\nGenerated: {prompt + continuation!r}")
print(f"Latency:   {latency_ms:.1f} ms on CPU")
