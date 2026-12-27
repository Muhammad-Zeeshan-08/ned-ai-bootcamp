# Week 4 · Deep Learning in Practice

## Learning objectives

By the end of this week, students can:
- Build a small neural network with PyTorch and explain its inputs, layers, predictions, loss and parameter updates.
- Read training and validation curves and recognise underfitting and overfitting.
- Use a CNN and adapt a pretrained vision backbone for a small image task.
- Explain tokenization, embeddings, positional information and attention at a high level.
- Run a pretrained model for inference and expose a prediction through a simple Streamlit app.
- Document data, evaluation, limitations, compute and reproducibility.

## Approved class sequence

| Day | Class | Focus | Student output |
|---|---|---|---|
| Saturday | 1 · Neural Networks & PyTorch Foundations | Tensors, neurons, layers, forward pass, loss, gradients, optimizers and training loop | Runnable MLP, baseline metric and learning curve |
| Saturday | 2 · Deep Learning Training & Generalization | Validation, under/overfitting, regularization, checkpointing, scheduling and experiments | Experiment comparison, learning curves and best checkpoint |
| Saturday | 3 · CNNs, Transfer Learning & Pretrained Models | Image tensors, convolution, feature maps, transfer learning, preprocessing and evaluation | Transfer-learning notebook/script, metrics and example predictions |
| Sunday | 4 · Attention, Transformers & Model Inference | Tokenization, embeddings, positional information, attention, pretrained inference, serving and failure cases | Inference demo and architecture explanation |
| Sunday | 5 · TA-led Project Class | Small neural network or transfer-learning solution, evaluation, saved artifacts and Streamlit UI | Reproducible project repository and prediction demo |

The approved detailed checklist is in [DAILY-PLAN.md](DAILY-PLAN.md). Module 4 has four trainer-led classes and one TA-led project class. Classes 1–3 are on Day 1; Classes 4–5 are on Day 2.

## Directory map

- `day1/01_neural_networks/`: tensors, layers, forward pass, loss, backpropagation, training loop, MLP mini-project, Streamlit Digit Studio (`web/app.py`), and [lab1_mlp_digits.md](day1/01_neural_networks/lab1_mlp_digits.md).
- `day1/02_training_and_generalization/`: validation, overfitting, regularization, checkpointing, controlled experiments, Streamlit Optimizer & Regularization Lab (`web/app.py`), and [lab2_controlled_experiment.md](day1/02_training_and_generalization/lab2_controlled_experiment.md).
- `day1/03_cnns/`: image tensors, convolutions, feature maps, pretrained backbones, image-classifier mini-project, and [lab3_resnet_transfer_learning.md](day1/03_cnns/lab3_resnet_transfer_learning.md).
- [Student marks recap](day2/00_student_marks/README.md) starts with a linear neuron and explores loss, gradient descent and a tiny CNN edge detector. Hidden layers and the exam predictor are optional.
- `day2/01_transformers_and_inference/`: tokenization, next-token prediction, embeddings, attention, pretrained inference, and [lab4_attention_and_inference.md](day2/01_transformers_and_inference/lab4_attention_and_inference.md). The autocomplete UI is a learning demonstration for Class 4, not a required Class 5 project component.
- `day2/02_prediction_studio_starter/`: Class 5 Streamlit image-prediction starter using the Chapter 3 checkpoint (includes 5 test PNGs in `sample_images/`).
- [ASSIGNMENT.md](ASSIGNMENT.md): simple Week 4 take-home assignment (Track A: extend Prediction Studio; Track B: optional Pythia-14M or custom 3-class image app).
- `../playground/dl/index.html`: offline interactive Deep Learning Playground (Neuron & Activations, Backpropagation & Optimizers, CNN Filter & Pooling, and Self-Attention & Sampling).

Each chapter includes a README, runnable lessons and a practical exercise. Read the chapter README before running its scripts; it explains the purpose, command and expected result.

## Setup

Python 3.12 is recommended.

```bash
# If you already have an active .venv (from Weeks 1, 2, or 3):
pip install -r week4/requirements.txt

# Or create a fresh Week 4 environment (from repo root):
python3 -m venv week4/.venv
source week4/.venv/bin/activate        # Windows PowerShell: week4\.venv\Scripts\Activate.ps1
pip install -r week4/requirements.txt
```

The MLP, CNN classroom subset, and `EleutherAI/pythia-14m` model (`day2/01_transformers_and_inference/models/pythia-14m/`, ~29 MB bundled in this repo) all run locally on CPU with no model download. For Class 4 Transformer lessons, install the package dependencies once:

```bash
python -m pip install -r week4/requirements-transformers.txt
```

## Run the practical work

Run commands from the repository root after activating the environment:

```bash
# Day 1
python week4/day1/01_neural_networks/05_mini_digit_classifier.py
streamlit run week4/day1/01_neural_networks/web/app.py
python week4/day1/02_training_and_generalization/07_mini_experiment.py
streamlit run week4/day1/02_training_and_generalization/web/app.py
python week4/day1/03_cnns/05_mini_cifar10_transfer.py --per-class 10 --epochs 1

# Day 2 · Class 4 (Transformers & pretrained Pythia-14M inference)
python week4/day2/01_transformers_and_inference/01_tokenization.py
python week4/day2/01_transformers_and_inference/02_embeddings.py
python week4/day2/01_transformers_and_inference/03_next_token_prediction.py
streamlit run week4/day2/01_transformers_and_inference/web/app.py

# Day 2 · Class 5 (Prediction Studio; requires the Chapter 3 checkpoint above)
streamlit run week4/day2/02_prediction_studio_starter/app.py
```

For Class 5, run the Chapter 3 command above first so `week4/day1/03_cnns/artifacts/resnet18_cifar10_best.pt` exists, then launch Streamlit and upload any PNG from `week4/day2/02_prediction_studio_starter/sample_images/`. See [day2/02_prediction_studio_starter/README.md](day2/02_prediction_studio_starter/README.md) for the `# TODO` extensions and `MODEL_CARD.md`.

## Compute and responsible use

Use the smallest sample and batch size that demonstrates the concept. If GPU memory is limited, lower batch size or image size; if no GPU is available, use the CPU path and fewer epochs. Never commit downloaded datasets or model checkpoints. Use synthetic or approved data and do not train on identifiable student data without institutional approval.
