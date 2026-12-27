# Autocomplete lab

Keep the input fixed while changing the prediction method. Start with **I am interested in machine** and **I am repairing the machine**. These are invented classroom examples.

From the repository root, activate the [Week 4 environment](../../../README.md#setup).

```bash
python week4/day2/01_transformers_and_inference/web/train_transformer.py
python -m streamlit run week4/day2/01_transformers_and_inference/web/app.py
```

Open [the autocomplete app](http://127.0.0.1:8501) and choose **Tiny Transformer**. If the saved model already exists, skip training. Streamlit prints the address to use if port 8501 is busy.

1. **Tokens** shows one box per word with its ID. Try repeating a word.
2. **Embedding** shows the start of a learned row. Select machine and switch sentences.
3. **Next word** shows the top three choices. Click **Accept suggestion** to add one word and predict again.

Uvicorn starts the separate optional API. Its [interactive docs](http://127.0.0.1:8000/docs) and [health check](http://127.0.0.1:8000/health) work when that server is running. Visiting its root returns 404 because the API has no home page.

## Which engine should I choose?

| Engine | What it uses | What to inspect |
|---|---|---|
| Prefix lookup | First matching training sentence | Try “I love machine”. No match means no suggestion. |
| Last word counts | The word immediately before the cursor | Both example prompts give the same counts. |
| Tiny Transformer | Up to 16 known words and their positions | Try each sentence. Click Accept suggestion to add a word. Inspect attention only as a bonus. |
| Last character counts | Just the final character, including a space | Why does a trailing space change the answer? |
| Character GRU | A recurrent model that reads up to 24 characters in order | Optional. First run `python week4/day2/01_transformers_and_inference/web/train.py`. |
| Pretrained Pythia-14M | A separate Transformer with its own tokenizer | Optional. Inspect the shapes and generation time. |

The **Bonus · Q, K and V by hand** tab works without a checkpoint. It uses invented numbers from [bonus/02_attention.py](../bonus/02_attention.py). The two attention displays under Tiny Transformer use the actual trained model. The offline [keyboard demo](ghost_text.html) implements just prefix lookup. Press Tab to accept and Esc to dismiss.

## What training does

[examples.py](examples.py) separates 16 training sentences, three validation sentences and two reserved test sentences before creating examples. The counting rules and vocabularies use training text only. The local word model trains on CPU with seed 42, two heads, 16 numbers per word and one block. It saves the lowest validation loss checkpoint to `artifacts/word_transformer.pt`. The optional GRU has separate weights and a learning curve. The scripts leave test rows unused. No benchmark claim is intended.

The tiny word model lowercases text and splits on spaces. Unknown words, punctuation it has never seen and inputs over 16 words are reported. It can memorize examples or produce poor suggestions. Compare word and character models qualitatively because their prediction units differ. Use invented text and keep private records out of the app.

## Optional pretrained inference and API

Open another terminal at the repository root. Activate the environment there too. The first call needs internet to download Pythia-14M. After it is cached you can run locally.

```bash
python -m pip install -r week4/requirements-transformers.txt
python week4/day2/01_transformers_and_inference/bonus/05_pretrained_inference.py
python -m uvicorn api:app --app-dir week4/day2/01_transformers_and_inference/web --port 8000
```

Visit [the local API documentation](http://127.0.0.1:8000/docs). Choose `POST /complete`, then **Try it out**. Supply `{"prompt":"I am interested in machine","max_new_tokens":4}`. Inspect the continuation, elapsed time and full output shape including the original input. The API serves Pythia. The tiny word model runs in Streamlit.
