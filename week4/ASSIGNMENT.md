# Week 4 Assignment: Small Deep Learning Prediction App

**Due:** Before next Saturday's class
**Submission:** Push your project to a public GitHub repository and submit the link (keep `artifacts/` and `*.pt` in `.gitignore`).

Keep this project small, clear, and reproducible. CPU is enough for both tracks.

---

## Choose One Track

- **Track A (Standard, Recommended):** Complete and extend the Class 5 starter in [`day2/02_prediction_studio_starter/`](day2/02_prediction_studio_starter/) (ResNet18 transfer learning on the offline CIFAR-10 classroom subset + Streamlit upload UI).
- **Track B (Optional Challenge):** Build the same small Streamlit prediction app + `pytest` + `MODEL_CARD.md` using either:
  - A small pretrained Hugging Face model (`EleutherAI/pythia-14m`) with 3 working prompts and 3 documented failure cases, or
  - ResNet18 transfer learning on a tiny 3-class custom image dataset (no private faces or personal data).

---

## Required Deliverables (Track A)

1. **Train and compare once:** Run `week4/day1/03_cnns/05_mini_cifar10_transfer.py` (baseline frozen ResNet18), then make **1 controlled change** (for example `--fine-tune` or `--epochs 3`).
2. **Report honest metrics:** Record the majority-class baseline, validation accuracy, held-out test accuracy, and the learning curve / confusion matrix.
3. **Inspect 2 mistakes:** Pick 2 wrong predictions from `test_predictions.csv` or the confusion matrix and briefly explain why the model might have confused them.
4. **Extend the Streamlit app:** In `app.py`, add 1 small improvement (for example, a low-confidence warning banner below 50% or inference latency in milliseconds). Test uploads with `sample_images/`.
5. **Add 1 test:** Add 1 passing test in `tests/test_inference_contracts.py` and run `pytest`.
6. **Document it:** Complete `README.md` (exact run commands) and `MODEL_CARD.md` (dataset license, split, metrics, compute used, limitations, and when not to use the model).

---

## Rubric (100%)

Matches the approved Class 5 rubric in [DAILY-PLAN.md](DAILY-PLAN.md).

| Criterion | Weight |
| --- | ---: |
| Data/split and baseline | 20% |
| Model/training correctness | 20% |
| Evaluation and error analysis | 20% |
| App integration and usability | 15% |
| Reproducibility and documentation | 10% |
| Explanation and demo | 15% |
