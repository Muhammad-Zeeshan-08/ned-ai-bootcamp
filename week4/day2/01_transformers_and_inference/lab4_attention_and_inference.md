# Lab 4 · Test a Pretrained Transformer in 20 Minutes

## Goal
Use `EleutherAI/pythia-14m` to inspect tokens, embeddings, next-token probabilities, and one real failure case.

Run from the repository root with `week4/.venv` active (install `week4/requirements-transformers.txt` once if needed).

## 4 Quick Steps

1. **Tokenize any sentence (5 min):**
   Run `python week4/day2/01_transformers_and_inference/01_tokenization.py`.
   Add one new word (like `"unbelievable"`) to see how a real tokenizer splits subwords and changes sequence length.

2. **Inspect embeddings (5 min):**
   Run `python week4/day2/01_transformers_and_inference/02_embeddings.py`.
   Compare the first 4 numbers for `" machine"` in both sentences. Are they the same before attention runs?

3. **Compare next-token predictions (5 min):**
   Run `python week4/day2/01_transformers_and_inference/03_next_token_prediction.py`.
   Fill in this table (or test inside `python -m streamlit run week4/day2/01_transformers_and_inference/web/app.py`):

   | Prompt | Top predicted token | Probability | Helpful or wrong? |
   | --- | --- | --- | --- |
   | `I am interested in machine` | | | |
   | `I am repairing the machine` | | | |
   | `The capital of France is` | | | |

4. **Log 1 success and 1 failure (5 min):**
   Try 2 prompts of your own in the Streamlit app (with **Pretrained Pythia-14M** selected). Record one sensible continuation and one wrong or repetitive continuation.

## Optional Bonus
Open the **Bonus · Q, K and V by hand** tab in the Streamlit app or explore `bonus/` if you want to inspect the low-level math.
