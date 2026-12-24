"""
Optional pretrained Transformer inference demo.
=============================================
Install the optional dependencies first:
  python -m pip install -r week4/requirements-transformers.txt

Run:
  python week4/chapter-04-transformers-and-autocomplete/mini-project/pretrained_inference.py

The first run downloads sshleifer/tiny-gpt2. It is a very small pretrained
causal language model intended for a classroom inference demonstration.
"""
from time import perf_counter

import torch


MODEL_NAME = "sshleifer/tiny-gpt2"


def load_pretrained_model():
    """Load the tokenizer and pretrained causal language model."""
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as error:
        raise RuntimeError(
            "Install optional packages with "
            "'python -m pip install -r week4/requirements-transformers.txt'."
        ) from error

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Download (or load from local cache) the matching tokenizer and pretrained weights.
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    model.to(device)
    # eval() disables training-only behavior such as dropout during inference.
    model.eval()
    return tokenizer, model, device


def generate_completion(prompt, tokenizer, model, device, max_new_tokens=24):
    """Generate a short continuation and return input/output shape information."""
    # Tokenization turns the user's text into integer IDs.
    encoded = tokenizer(prompt, return_tensors="pt")
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    # Measure wall-clock inference latency with gradients disabled.
    start_time = perf_counter()
    with torch.no_grad():
        # generate() predicts one next token at a time up to max_new_tokens.
        # temperature controls randomness; top_k and top_p trim unlikely tokens.
        generated_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.8,
            top_k=20,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )
    latency_ms = (perf_counter() - start_time) * 1000

    # The output includes the original prompt, so decode only new token IDs.
    new_token_ids = generated_ids[0, input_ids.shape[1] :]
    continuation = tokenizer.decode(new_token_ids, skip_special_tokens=True)

    return {
        "continuation": continuation,
        "input_shape": list(input_ids.shape),
        "output_shape": list(generated_ids.shape),
        "input_tokens": int(input_ids.shape[1]),
        "output_tokens": int(generated_ids.shape[1]),
        "latency_ms": round(latency_ms, 2),
    }


def main():
    """Run one inference example and print its model I/O details."""
    tokenizer, model, device = load_pretrained_model()
    prompt = "A neural network learns"
    result = generate_completion(prompt, tokenizer, model, device)

    print("model:", MODEL_NAME)
    print("device:", device)
    print("prompt:", prompt)
    print("continuation:", result["continuation"])
    print("input tensor shape:", result["input_shape"])
    print("output tensor shape:", result["output_shape"])
    print("input tokens:", result["input_tokens"])
    print("output tokens:", result["output_tokens"])
    print("generation latency (ms):", result["latency_ms"])


if __name__ == "__main__":
    main()
