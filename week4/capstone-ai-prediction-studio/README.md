# Class 5 · Deep Learning Prediction Demo

Build a small, reproducible deep-learning model and make its predictions available through a Streamlit interface. Choose either a small PyTorch neural network or a transfer-learning model. The starter uses a pretrained ResNet18 adapted to CIFAR-10 as one example route.

## Files: what to edit and what to run?

| File | Student action | Purpose |
|---|---|---|
| `vision.py` | Read and extend if needed | Load the trained CNN, apply matching transforms, validate and classify an image |
| `app.py` | Read and extend if needed | Provide the Streamlit upload and prediction interface |
| `tests/test_inference_contracts.py` | Run and extend | Check image validation and inference contracts |
| `MODEL_CARD.md` | Complete | Record intended use, data, metrics and limitations |
| `README.md` | Complete | Record setup, training, evaluation and run instructions |

The Chapter 3 training script creates the example checkpoint. It uses a small balanced CIFAR-10 subset, so results are for teaching and are not a benchmark.

## Setup and train

From the repository root, activate the Week 4 environment and install the requirements:

```bash
python -m pip install -r week4/requirements.txt
python week4/chapter-03-cnns/mini-project/train.py --per-class 30 --epochs 2
```

The first run downloads CIFAR-10 and the pretrained ResNet18 weights. The checkpoint is saved under:

```text
week4/chapter-03-cnns/mini-project/artifacts/resnet18_cifar10_best.pt
```

For a CPU-only laptop, reduce the workload:

```bash
python week4/chapter-03-cnns/mini-project/train.py --per-class 10 --epochs 1
```

## Run the app

Read through `vision.py` to understand checkpoint restoration, preprocessing and prediction, then launch Streamlit from the repository root:

```bash
streamlit run week4/capstone-ai-prediction-studio/app.py
```

Upload a PNG or JPEG image. The app validates that it can be decoded, applies the preprocessing paired with the pretrained weights, and displays the predicted class and confidence. The class names correspond to CIFAR-10; unrelated images may receive misleading predictions.

## Verify

```bash
python -m pytest -q week4/capstone-ai-prediction-studio/tests
```

## What to document

Record the dataset source and licence, class labels, train/validation/test split, baseline, training settings, selected checkpoint, validation and held-out test metrics, class-wise errors, example predictions, device and known limitations. Do not commit downloaded data or model checkpoints.
