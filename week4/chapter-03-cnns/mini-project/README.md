# Chapter 3 Mini-project · CIFAR-10 Transfer Learning

## Goal

Adapt a pretrained ResNet18 image classifier to CIFAR-10's ten image classes. The task demonstrates the full transfer-learning workflow: prepare images, freeze a pretrained backbone, train a new output layer, choose a checkpoint with validation data and inspect held-out errors.

## Run from the repository root

```bash
python week4/chapter-03-cnns/mini-project/train.py
```

The first run downloads CIFAR-10 and the pretrained ResNet18 weights. The script uses balanced, reproducible subsets so the exercise is small enough for a classroom machine.

Optional fine-tuning unfreezes the final ResNet block as well as the new classifier:

```bash
python week4/chapter-03-cnns/mini-project/train.py --fine-tune
```

For a smaller CPU run:

```bash
python week4/chapter-03-cnns/mini-project/train.py --per-class 10 --epochs 1
```

## What the script does

1. Loads the pretrained ResNet18 weights and obtains the matching preprocessing configuration.
2. Applies random crop/flip augmentation only to training images; validation and test images use deterministic inference transforms.
3. Builds balanced training, validation and held-out test subsets.
4. Calculates a simple majority-class baseline on the validation set.
5. Freezes the pretrained backbone, replaces the final layer with a ten-class classifier and trains it.
6. Optionally unfreezes the final backbone block for fine-tuning.
7. Selects the best checkpoint using validation accuracy.
8. Evaluates the held-out test subset once and prints class-wise precision, recall and F1.
9. Saves a learning curve, confusion matrix and prediction CSV.

## Understand the outputs

Files are written to the ignored `artifacts/` directory:

- `resnet18_cifar10_best.pt` — best validation checkpoint, class names and preprocessing metadata.
- `learning_curve.png` — training loss and validation accuracy across epochs.
- `confusion_matrix.png` — which true classes were predicted as each class.
- `test_predictions.csv` — actual and predicted labels for individual test examples.

A small sample can produce unstable metrics. Explain the dataset size and compute limits when reporting results. Do not treat the classroom score as a benchmark.

## Data and responsible use

CIFAR-10 is used as a teaching dataset. Check its current terms before reusing or redistributing images. Do not substitute private student images without explicit institutional approval.
