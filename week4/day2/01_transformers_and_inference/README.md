# Class 4 · Transformers & Pretrained Model Inference

Try finishing **I am interested in machine** and **I am repairing the machine**. How does a Transformer turn your sentence into a next-token prediction?

## Setup (once)

Stay in the repository root with `week4/.venv` active (`source week4/.venv/bin/activate`, or on Windows PowerShell `week4\.venv\Scripts\Activate.ps1`), then install the optional Transformer packages once:

```bash
python -m pip install -r week4/requirements-transformers.txt
```

All three main lessons load **`EleutherAI/pythia-14m`** (~29 MB safetensors, CPU-friendly), which is bundled inside [`models/pythia-14m/`](models/pythia-14m/) so students can run offline right after `git pull` with no model download.

## Three Simple Lessons

| Run | What to look for |
|---|---|
| [01 · Tokenization](01_tokenization.py) | Split real sentences into subword tokens and integer IDs |
| [02 · Embeddings](02_embeddings.py) | Inspect the learned vector for `" machine"` in both sentences |
| [03 · Next-token prediction](03_next_token_prediction.py) | See real top-5 probabilities, one failure case, and `.generate()` latency |

```bash
python week4/day2/01_transformers_and_inference/01_tokenization.py
python week4/day2/01_transformers_and_inference/02_embeddings.py
python week4/day2/01_transformers_and_inference/03_next_token_prediction.py
```

## Try the Autocomplete App

```bash
python -m streamlit run week4/day2/01_transformers_and_inference/web/app.py
```

Keep **Pretrained Pythia-14M** selected, compare both prompts, and try the [short lab](lab4_attention_and_inference.md).

## Optional Bonus (Not Required for Class 4)

Curious how attention math and training from scratch work under the hood? Explore [`bonus/`](bonus/) (`01_embedding_math.py` through `05_pretrained_inference.py`), `web/train_transformer.py`, and the [app/API guide](web/README.md).
