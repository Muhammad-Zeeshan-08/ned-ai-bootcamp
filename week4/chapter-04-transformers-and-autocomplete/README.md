# Chapter 4 — Transformers & Autocomplete

**Outcome:** build a ghost-text autocomplete interface and understand how next-character prediction works.

Lessons: character tokenization and sequence length; n-gram next-character counts; embeddings; positional information; Q/K/V and multi-head self-attention; causal masks; pretrained Transformer inference; model input/output shapes and latency.

**Mini-project — Tiny Autocomplete:** use the staged prediction engines in `mini-project/app.py`: prefix lookup, n-gram counts, a trained GRU and optional pretrained tiny GPT-2 inference. Open `mini-project/ghost_text.html` for the keyboard-first prefix baseline (`Tab` accepts; `Esc` dismisses). The pretrained model is optional and requires `week4/requirements-transformers.txt`. It is an inference demonstration, not a production coding assistant.

For the introductory FastAPI endpoint, install the optional dependencies and run the command in `mini-project/README.md`. Do not spend this class on prompt engineering or RAG.
