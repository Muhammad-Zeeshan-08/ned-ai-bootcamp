# Week 4 · Deep Learning in Practice

## Learning objectives

By the end of this week, students can:
- Build a small neural network with PyTorch and explain its input, layers, prediction, loss and parameter updates.
- Read training and validation curves and recognise underfitting and overfitting.
- Use a convolutional neural network and a pretrained vision backbone for image inference.
- Explain tokenization, embeddings, positional information and attention at a high level.
- Run a pretrained model for inference and expose predictions through a simple Streamlit app.
- Document data, evaluation, limitations and reproducibility.

## Where this learning applies and what you can build

Deep learning is used for image classification, speech, document understanding, recommendation, and language interfaces. The practical outcomes this week are a PyTorch neural-network classifier, a controlled generalization experiment, a CNN transfer-learning demo, a pretrained Transformer inference demo, and a reproducible deep-learning prediction app.

## Bigger picture: AI engineering and Azure AI-103

Neural networks are a foundation for modern vision and language models. This week focuses on model mechanics and inference. Prompt engineering, RAG and tool-using assistants are later topics in the wider bootcamp and are intentionally out of scope here. The concepts prepare students to reason about model inputs, outputs, compute, evaluation and deployment in later Azure AI-103-aligned modules.

## Weekend flow

| Day | Class | Focus | Mini-project / output |
|---|---|---|---|
| Saturday | 1 | Neural Networks & PyTorch Foundations | MLP classifier, loss curve, baseline and architecture explanation |
| Saturday | 2 | Deep Learning Training & Generalization | Controlled experiment table, learning curves and best checkpoint |
| Sunday | 3 | CNNs, Transfer Learning & Pretrained Models | Pretrained image classifier, class-wise evaluation and example predictions |
| Sunday | 4 | Attention, Transformers & Model Inference | Ghost-text autocomplete, pretrained inference example and model I/O inspection |
| Sunday | 5 | TA-led integration project (150 minutes) | AI Prediction Studio with image and text inference tabs |

The detailed approved class plan is recorded in [DAILY-PLAN.md](DAILY-PLAN.md).

## Directory map

- `chapter-01-neural-networks/`: tensors, layers, forward pass, loss, training loop and MLP mini-project.
- `chapter-02-training-and-generalization/`: validation, overfitting, regularization, checkpointing and controlled experiments.
- `chapter-03-cnns/`: image tensors, convolutions, feature maps, pretrained backbones and image-classifier mini-project.
- `chapter-04-transformers-and-autocomplete/`: tokenization, next-token prediction, embeddings, attention, pretrained inference and autocomplete mini-project.
- `capstone-ai-prediction-studio/`: two-tab Streamlit integration project for Chapters 3 and 4.

Each chapter has a README, short lessons and a mini-project. Advanced/optional inference dependencies are kept separate from the CPU-friendly base setup.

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

The MLP and character-level autocomplete run on CPU. CNN transfer learning is designed for a small sample and also has a CPU path, but a Colab GPU is recommended. Pretrained Transformer inference downloads its small model on first use and is optional.

For the optional Hugging Face inference demo:

```bash
python -m pip install -r week4/requirements-transformers.txt
```

## Quick run commands

From the repository root, with the Week 4 environment active:

```bash
python week4/chapter-01-neural-networks/mini-project/train.py
python week4/chapter-02-training-and-generalization/mini-project/experiment.py
python week4/chapter-03-cnns/mini-project/train.py
python week4/chapter-04-transformers-and-autocomplete/mini-project/train.py
streamlit run week4/chapter-04-transformers-and-autocomplete/mini-project/app.py
```

Run the standalone keyboard-first prefix baseline by opening `week4/chapter-04-transformers-and-autocomplete/mini-project/ghost_text.html` in a browser. Run the Class 5 image-classification starter after training the Chapter 3 model:

```bash
streamlit run week4/capstone-ai-prediction-studio/app.py
python -m compileall -q week4
python -m pytest -q week4/capstone-ai-prediction-studio/tests
```

## Compute and data

Use the smallest sample and batch size that demonstrates the concept. If GPU memory is limited, lower the batch size. If no GPU is available, use the CPU path and fewer epochs. Never commit downloaded datasets or model checkpoints. The autocomplete corpus is synthetic classroom text, not student records. Do not train on identifiable student data without explicit institutional approval.
