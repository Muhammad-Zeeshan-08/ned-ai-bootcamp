# Chapter 4 · Attention, Transformers & Model Inference

**Learning outcome:** explain tokenization, embeddings, positional information, Q/K/V, self-attention and Transformer blocks at a high level; inspect a pretrained model's input/output and failure cases.

## Key ideas

- **Tokenization:** split text into model units and map each unit to an integer token ID.
- **Sequence length:** number of token IDs in one input sequence; it is not necessarily the number of words or characters.
- **Next-token prediction:** use earlier tokens to assign scores to possible next tokens.
- **Embedding:** a learned vector looked up using a token ID.
- **Positional information:** a representation of where a token occurs in the sequence.
- **Self-attention:** calculate how much information each token position should take from other positions.
- **Query, key and value:** learned representations used to calculate attention scores and combine information.
- **Causal mask:** prevents a token from using future positions when predicting the next token.
- **Inference:** run a trained model on new inputs without updating its parameters.

## Lessons

Run from the repository root:

1. `python week4/chapter-04-transformers-and-autocomplete/lessons/01_tokenization.py` — map characters to IDs and inspect sequence length.
2. `python week4/chapter-04-transformers-and-autocomplete/lessons/02_next_token_prediction.py` — count which character follows a context; compare this baseline with a learned model.
3. `python week4/chapter-04-transformers-and-autocomplete/lessons/03_embeddings.py` — inspect how token IDs select learned vectors.
4. `python week4/chapter-04-transformers-and-autocomplete/lessons/04_attention.py` — calculate attention weights and inspect multi-head attention tensor shapes.
5. `python week4/chapter-04-transformers-and-autocomplete/lessons/05_tiny_transformer.py` — add positional information, inspect a causal mask and pass a batch through a small Transformer encoder.
6. `python week4/chapter-04-transformers-and-autocomplete/lessons/06_pretrained_inference.py` — run a pretrained causal language model and inspect token IDs, input/output shapes and latency.

The first five lessons use small local examples. The sixth lesson requires the optional Hugging Face packages and downloads a tiny pretrained model on first use:

```bash
python -m pip install -r week4/requirements-transformers.txt
python week4/chapter-04-transformers-and-autocomplete/lessons/06_pretrained_inference.py
```

## Autocomplete demonstration

The Chapter 4 mini-project compares prefix lookup, next-character counts and a small GRU. The optional pretrained tiny GPT-2 path demonstrates inference. The ghost-text interface shows why a suggestion should remain optional until the user accepts it. This is a teaching example, not a production coding assistant.

Run the local character model and interface:

```bash
python week4/chapter-04-transformers-and-autocomplete/mini-project/train.py
streamlit run week4/chapter-04-transformers-and-autocomplete/mini-project/app.py
```

## Scope

This class covers Transformer foundations and model inference. Prompt engineering and RAG are taught later and are out of scope here. The autocomplete exercise is a Class 4 learning demonstration; it is not a required part of the Class 5 project.
