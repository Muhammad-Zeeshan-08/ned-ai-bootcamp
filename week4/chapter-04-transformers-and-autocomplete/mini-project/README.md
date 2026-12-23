# Chapter 4 Mini-project · Ghost-text Autocomplete

## Build progression

The interface stays the same while the prediction engine changes:

1. **Prefix lookup:** find a known word that begins with the typed prefix.
2. **N-gram counts:** use the previous character to count likely next characters.
3. **Tiny GRU:** learn embeddings and a recurrent next-character predictor from a small synthetic corpus.
4. **Pretrained tiny GPT-2:** optional inference-only extension using a pretrained causal language model.

The standalone `ghost_text.html` shows the prefix baseline with keyboard controls. Press **Tab** to accept a suggestion and **Esc** to dismiss it.

## Run the classroom model

From the repository root:

```bash
python week4/chapter-04-transformers-and-autocomplete/mini-project/train.py
streamlit run week4/chapter-04-transformers-and-autocomplete/mini-project/app.py
```

## Optional pretrained inference

Install `week4/requirements-transformers.txt`, then run:

```bash
python week4/chapter-04-transformers-and-autocomplete/mini-project/pretrained_inference.py
uvicorn api:app --app-dir week4/chapter-04-transformers-and-autocomplete/mini-project --reload
```

The first pretrained run downloads `sshleifer/tiny-gpt2`. The API exposes `GET /health` and `POST /complete`. It reports input/output tensor shapes and latency. CPU is supported; a GPU is optional.

## Data and limitations

The GRU corpus is short synthetic classroom text. The pretrained model is a demonstration, not a production coding assistant. Predictions can be wrong, repetitive or inappropriate. Do not train on private student data.
