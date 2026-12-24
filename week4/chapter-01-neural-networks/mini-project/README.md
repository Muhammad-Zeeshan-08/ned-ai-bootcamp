# Chapter 1 Mini-project · MNIST Digit Classifier

## Problem Statement
> A postal sorting office scans thousands of handwritten postal codes (digits 0 to 9) every day. Manual sorting is slow and error-prone. Your team needs a small, inspectable neural network baseline in PyTorch that reads 28x28 grayscale digit images, beats a simple majority-class baseline, and shows clearly how training and validation loss evolve across epochs.

## What We Are Trying to Achieve
- Build an end-to-end PyTorch Multilayer Perceptron (`nn.Module`) from scratch.
- Compare the trained model against a majority-class baseline on the exact same split.
- Plot training and validation learning curves to verify the network is actually learning.
- Save the best validation checkpoint and evaluate the reserved MNIST test set **once** after training finishes.

## Run from the repository root (with `week4/.venv` active)

```bash
python week4/chapter-01-neural-networks/mini-project/train.py
```

The script prints the majority-class baseline, training loss, validation loss, and validation accuracy. It saves the best validation checkpoint, run config, and a learning-curve image under the ignored `artifacts/` directory.

For the guided student exercise, see [lab1_mlp_digits.md](../lab1_mlp_digits.md).
