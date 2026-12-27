"""
Load Pythia-14M and generate text for the pretrained model bonus, Streamlit and FastAPI.
See bonus/05_pretrained_inference.py for installation and download instructions.

This is a helper file. Python loads it when you run the lesson below.
Run from the repository root with the Week 4 environment active.
python week4/day2/01_transformers_and_inference/bonus/05_pretrained_inference.py
"""

from pathlib import Path
from time import perf_counter

import torch


MODEL_NAME = "EleutherAI/pythia-14m"
LOCAL_MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "pythia-14m"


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
    source = LOCAL_MODEL_DIR if LOCAL_MODEL_DIR.exists() else MODEL_NAME
    # Load from the bundled repo folder when present (no download needed).
    try:
        tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            source, use_safetensors=True, local_files_only=True
        )
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, use_safetensors=True)
    model.to(device)
    # eval() switches the model from training mode to inference mode, turning off
    # training-only behavior such as Dropout so predictions stay consistent.
    # It does NOT turn off gradient tracking by itself; we use torch.inference_mode() below.
    model.eval()
    return tokenizer, model, device


def generate_completion(
    prompt,
    tokenizer,
    model,
    device,
    max_new_tokens=24,
    temperature=0.8,
    top_k=20,
    top_p=0.9,
    do_sample=True,
):
    """Generate a short continuation and return input/output shape information."""
    # Tokenization turns the user's text into integer IDs.
    encoded = tokenizer(prompt, return_tensors="pt")
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    generate_kwargs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,  # False = greedy (always pick #1 logit); True = weighted sample
        "pad_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        # Sampling controls (applied to raw model scores called "logits" before picking a token):
        # - temperature: divides logits before softmax. Low = safer/sharper; high = more varied/risky.
        # - top_k: keeps only the k highest-scoring tokens (zeros out all other ~50k tokens).
        # - top_p: keeps the smallest group of top tokens whose probabilities sum to >= p (e.g. 0.9 = 90%).
        generate_kwargs["temperature"] = max(float(temperature), 0.05)
        generate_kwargs["top_k"] = int(top_k)
        generate_kwargs["top_p"] = float(top_p)

    # Measure wall-clock inference latency.
    # torch.inference_mode() skips gradient tracking for faster, lower-memory prediction.
    start_time = perf_counter()
    with torch.inference_mode():
        generated_ids = model.generate(**generate_kwargs)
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


def inspect_prompt(prompt, tokenizer, model, device, top_k=5):
    """Inspect tokens, starting embedding, and top next-token probabilities for one prompt."""
    encoded = tokenizer(prompt, return_tensors="pt")
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    with torch.inference_mode():
        # Look up the static embedding vector before attention runs.
        embeddings = model.get_input_embeddings()(input_ids)
        # Forward pass to get raw scores (logits) for the next token after the prompt.
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits[0, -1]
        probabilities = torch.softmax(logits, dim=-1)
        top_probs, top_ids = probabilities.topk(top_k)

    ids_list = input_ids[0].tolist()
    return {
        "tokens": [tokenizer.decode([token_id]) for token_id in ids_list],
        "token_ids": ids_list,
        "embedding_shape": list(embeddings.shape),
        "last_embedding_preview": [round(value, 3) for value in embeddings[0, -1, :4].tolist()],
        "top_next_tokens": [
            {"token": tokenizer.decode([token_id]), "probability": float(probability)}
            for probability, token_id in zip(top_probs.tolist(), top_ids.tolist())
        ],
    }
