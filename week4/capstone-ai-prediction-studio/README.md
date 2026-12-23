# Capstone · AI Prediction Studio

Build a reproducible deep-learning demo using the pretrained CNN from Chapter 3. The autocomplete tab is an integration extension from Chapter 4. The two models do not depend on one another.

## Which files do I edit vs run?

| File | Edit or run? | Purpose |
|---|---|---|
| `vision.py` | **Edit TODOs 1–3** | Load the pretrained CNN, use its transforms, validate and score images |
| `autocomplete.py` | **Edit TODOs 1–4** | Load the character model and generate a continuation |
| `app.py` | **Edit TODO 4** | Connect inference functions to the Streamlit interface |
| `tests/test_inference_contracts.py` | **Run and extend** | Check input validation and output contracts |
| `MODEL_CARD.md` | **Complete** | Document intended use, data, metrics and limitations |
| `README.md` | **Complete** | Add environment, run steps and example predictions |

## Setup and run

From the repository root, activate the Week 4 environment and train the two chapter models:

```bash
python -m pip install -r week4/requirements.txt
python week4/chapter-03-cnns/mini-project/train.py
python week4/chapter-04-transformers-and-autocomplete/mini-project/train.py
```

Then implement the TODOs and run:

```bash
python -m pytest -q week4/capstone-ai-prediction-studio/tests
streamlit run week4/capstone-ai-prediction-studio/app.py
```

The CNN checkpoint is written to `week4/chapter-03-cnns/mini-project/artifacts/`. The text checkpoint is written to `week4/chapter-04-transformers-and-autocomplete/mini-project/artifacts/`. Generated checkpoints are ignored by Git; train them locally before launching the app.

## Two-day integration route

- Day 1: make each inference function work independently, validate tensor shapes and preprocessing, and inspect saved checkpoints.
- Day 2: integrate the two paths into Streamlit, add validation/error states, run tests and held-out evaluation, then document and demo.

The detailed sprint schedule and rubric are in [PROJECT-BRIEF.md](PROJECT-BRIEF.md).
