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

- `chapter-01-neural-networks/`: tensors, layers, forward pass, loss, training loop, MLP mini-project, and [lab1_mlp_digits.md](chapter-01-neural-networks/lab1_mlp_digits.md).
- `chapter-02-training-and-generalization/`: validation, overfitting, regularization, checkpointing, controlled experiments, and [lab2_controlled_experiment.md](chapter-02-training-and-generalization/lab2_controlled_experiment.md).
- `chapter-03-cnns/`: image tensors, convolutions, feature maps, pretrained backbones, image-classifier mini-project, and [lab3_resnet_transfer_learning.md](chapter-03-cnns/lab3_resnet_transfer_learning.md).
- `chapter-04-transformers-and-autocomplete/`: tokenization, next-token prediction, embeddings, attention, pretrained inference, and [lab4_attention_and_inference.md](chapter-04-transformers-and-autocomplete/lab4_attention_and_inference.md). The autocomplete UI is a learning demonstration for Class 4, not a required Class 5 project component.
- `capstone-ai-prediction-studio/`: Class 5 Streamlit image-prediction starter using the Chapter 3 checkpoint.

Each chapter includes a README, runnable lessons and a practical exercise. Read the chapter README before running its scripts; it explains the purpose, command and expected result.

## Setup

Python 3.12 is recommended.

### macOS / Linux

```bash
python3 -m venv week4/.venv
source week4/.venv/bin/activate
python -m pip install -r week4/requirements.txt
```

### Windows PowerShell

```powershell
py -3.12 -m venv week4/.venv
week4\.venv\Scripts\Activate.ps1
python -m pip install -r week4/requirements.txt
```

The MLP and character-level teaching model run on CPU. CNN transfer learning is designed for a small sample and supports CPU; Colab GPU is optional. The pretrained Transformer inference demo requires an optional download:

```bash
python -m pip install -r week4/requirements-transformers.txt
```

## Run the practical work

Run commands from the repository root after activating the environment:

```bash
python week4/chapter-01-neural-networks/mini-project/train.py
python week4/chapter-02-training-and-generalization/mini-project/experiment.py
python week4/chapter-03-cnns/mini-project/train.py
python week4/chapter-04-transformers-and-autocomplete/lessons/06_pretrained_inference.py
streamlit run week4/capstone-ai-prediction-studio/app.py
```

For the Class 4 character-level autocomplete exercise, see its chapter README. For Class 5, train the Chapter 3 model first, review the inference helper in `capstone-ai-prediction-studio/vision.py` (and extend `app.py`, `tests/`, and `MODEL_CARD.md`), then launch the Streamlit app.

## Compute and responsible use

Use the smallest sample and batch size that demonstrates the concept. If GPU memory is limited, lower batch size or image size; if no GPU is available, use the CPU path and fewer epochs. Never commit downloaded datasets or model checkpoints. Use synthetic or approved data and do not train on identifiable student data without institutional approval.
