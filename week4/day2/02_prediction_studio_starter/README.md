# Class 5 · Deep Learning Prediction Demo

Build a small, reproducible deep-learning model and make its predictions available through a Streamlit interface. Choose either a small PyTorch neural network or a transfer-learning model. The starter uses a pretrained ResNet18 adapted to CIFAR-10 as one example route.

## Quick start (3 steps)

Run from the repository root:

```bash
# 1. Activate the Week 4 environment
source week4/.venv/bin/activate        # Windows PowerShell: week4\.venv\Scripts\Activate.ps1

# 2. Generate the checkpoint once (~1 min on CPU; offline CIFAR-10 zip is already bundled)
python week4/day1/03_cnns/05_mini_cifar10_transfer.py --per-class 10 --epochs 1

# 3. Launch the Streamlit app
streamlit run week4/day2/02_prediction_studio_starter/app.py
```

When Streamlit opens, upload any PNG from `week4/day2/02_prediction_studio_starter/sample_images/` (`airplane.png`, `automobile.png`, `bird.png`, `cat.png`, `ship.png`).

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
python week4/day1/03_cnns/05_mini_cifar10_transfer.py --per-class 30 --epochs 2
```

CIFAR-10 is bundled offline in `week4/day1/03_cnns/data/cifar10_classroom_subset.zip`; the first run only downloads the pretrained ResNet18 weights (~45 MB). The checkpoint is saved under:

```text
week4/day1/03_cnns/artifacts/resnet18_cifar10_best.pt
```

For a CPU-only laptop, reduce the workload:

```bash
python week4/day1/03_cnns/05_mini_cifar10_transfer.py --per-class 10 --epochs 1
```

## Run the app

Read through `vision.py` to understand checkpoint restoration, preprocessing and prediction, then launch Streamlit from the repository root:

```bash
streamlit run week4/day2/02_prediction_studio_starter/app.py
```

Upload a PNG or JPEG image (five ready-to-use CIFAR-10 test PNGs are included in `sample_images/`). The app validates that it can be decoded, applies the preprocessing paired with the pretrained weights, and displays the predicted class and confidence. The class names correspond to CIFAR-10; unrelated images may receive misleading predictions.

Optional `# TODO (Class 5 extension)` prompts are included in `app.py` (for example, adding a low-confidence warning banner or inference latency display) and `tests/test_inference_contracts.py` (adding one new contract test).

## Verify

```bash
python -m pytest -q week4/day2/02_prediction_studio_starter/tests
```

## What to document

Record the dataset source and licence, class labels, train/validation/test split, baseline, training settings, selected checkpoint, validation and held-out test metrics, class-wise errors, example predictions, device and known limitations. Do not commit downloaded data or model checkpoints.
