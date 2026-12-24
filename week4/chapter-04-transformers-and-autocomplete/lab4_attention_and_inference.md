# Lab 4: Inspect Attention, Next-Token Prediction, and Pretrained Inference (Class 4)

## Problem Statement
> Your product team wants to understand how modern text models generate suggestions one token at a time and how to serve a small pretrained model behind a clean FastAPI endpoint and Streamlit UI. Before building LLM apps in Module 5, you need to trace tokenization, embeddings, self-attention weights, next-token sampling, and real failure cases on a small local model.

**Goal:** Trace a tiny Transformer's tokenization and attention weights, run a small character-level autocomplete model plus a FastAPI endpoint, and document both successful and failed predictions.
**Time Box:** 20 to 25 minutes.
**Starting Point:** Run `lessons/01_tokenization.py` through `lessons/05_tiny_transformer.py` first.

---

## Step-by-Step Tasks

1. **Train the tiny character-level Transformer on CPU:**
   ```bash
   python week4/chapter-04-transformers-and-autocomplete/mini-project/train.py
   ```
   - Inspect the printed training and validation loss and confirm the checkpoint was saved under `artifacts/`.
2. **Test temperature and greedy decoding:**
   - Open `week4/chapter-04-transformers-and-autocomplete/mini-project/app.py` (or launch `streamlit run week4/chapter-04-transformers-and-autocomplete/mini-project/app.py`).
   - Enter 3 short prefixes (for example, `"python "`, `"deep "`, and an unfamiliar word not in the tiny training sentences).
   - Compare temperature `0.2` (conservative/greedy) against `1.2` (creative/random).
3. **Test the FastAPI inference endpoint (optional stretch):**
   - Start the API: `uvicorn api:app --app-dir week4/chapter-04-transformers-and-autocomplete/mini-project --port 8000`
   - Open `http://127.0.0.1:8000/docs` and send one request to `POST /complete`.
4. **Document 2 successes and 2 failure cases:**
   - Record two prompts where the model completes sensibly and two where it fails (for example, out-of-domain words or repetition).
   - Explain in 2 sentences why a tiny character model trained on a few dozen sentences cannot generalize like a large pretrained LLM.

---

## Check Your Work
- Can you trace the exact tensor shape flow: token IDs `[B, T]` -> embeddings `[B, T, D]` -> logits `[B, T, vocab_size]` -> softmax probabilities?
- Did lowering temperature make predictions more repeatable while raising temperature increased randomness?
- Did you test at least one out-of-domain prompt to observe a clear failure case?

<details>
<summary>Instructor Reference Solution (Quick API Test with Python)</summary>

```python
import urllib.request
import json

payload = json.dumps({"prompt": "deep learning ", "max_new_tokens": 20}).encode("utf-8")
req = urllib.request.Request(
    "http://127.0.0.1:8000/complete",
    data=payload,
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req) as resp:
    print(resp.read().decode("utf-8"))
```

</details>
