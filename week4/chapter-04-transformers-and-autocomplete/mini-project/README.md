# Chapter 4 Mini-project · Ghost-text Autocomplete

## Problem Statement
> Modern coding and writing tools suggest the next few words as faint ghost text while you type, without taking over your cursor. To understand how next-token prediction actually works under the hood before building LLM apps in Module 5, your team builds one shared autocomplete UI and swaps the prediction engine from simple lookup rules up to a trained neural model and a pretrained Transformer.

## What We Are Trying to Achieve
- Compare four prediction engines behind the exact same UI: prefix lookup, n-gram counts, a small trained PyTorch character model, and an optional pretrained `sshleifer/tiny-gpt2` Transformer.
- Inspect token IDs, input/output tensor shapes, temperature sampling, latency, and real failure cases (such as out-of-domain prompts).
- Practice serving pretrained model inference behind an optional FastAPI endpoint (`POST /complete`) and a Streamlit UI.

For the guided student exercise, see [lab4_attention_and_inference.md](../lab4_attention_and_inference.md).

## Prediction stages

1. **Prefix lookup:** find a known teaching sentence that begins with the typed text. This is a lookup baseline, not a trained language model.
2. **N-gram counts:** count which character most often follows the last character in the teaching corpus. This simple baseline uses very little context.
3. **Tiny GRU:** train a neural model that embeds character IDs and uses a recurrent layer to score the next character from a fixed context window.
4. **Pretrained tiny GPT-2:** optional inference-only demonstration using a pretrained causal language model.

## Run the local character model

From the repository root:

```bash
python week4/chapter-04-transformers-and-autocomplete/mini-project/train.py
streamlit run week4/chapter-04-transformers-and-autocomplete/mini-project/app.py
```

Training uses the first eight synthetic sentences and reserves the remaining sentences for validation. It records training and validation loss, stops when validation loss stops improving, and saves the best checkpoint plus a learning curve under the ignored `artifacts/` folder.

In the app, select an engine, type a prefix and inspect the muted continuation. The suggestion is not inserted automatically, so the user must explicitly accept it.

## Standalone keyboard interaction

Open `ghost_text.html` directly in a browser to try the prefix-lookup baseline without Python:

- Type a phrase from the small teaching corpus.
- Press **Tab** to accept the grey continuation.
- Press **Esc** to dismiss it.
- Use **Clear** to start again.

## Optional pretrained inference and API

Install the optional packages:

```bash
python -m pip install -r week4/requirements-transformers.txt
```

Run the inference example:

```bash
python week4/chapter-04-transformers-and-autocomplete/mini-project/pretrained_inference.py
```

Start the optional FastAPI service:

```bash
uvicorn api:app --app-dir week4/chapter-04-transformers-and-autocomplete/mini-project --reload
```

The first pretrained run downloads `sshleifer/tiny-gpt2`. The API exposes `GET /health` and `POST /complete`, returning a continuation, input/output tensor shapes, and latency. CPU is supported, and a GPU is optional.

## Data and limitations

The GRU uses a short synthetic classroom corpus. It is intentionally too small to behave like a useful production language model. The pretrained model is a demonstration, not a production coding assistant. Outputs can be awkward, repetitive, factually wrong or inappropriate. Do not train on private student data. Prompt engineering and RAG are outside this class.
