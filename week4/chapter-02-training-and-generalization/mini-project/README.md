# Chapter 2 Mini-project · Controlled Regularization Experiments

## Problem Statement
> On a small 10,000-image handwritten-digit training set, a plain neural network quickly memorizes training examples while its validation loss stalls or climbs. Before shipping a model or touching the reserved test set, your team must run a controlled experiment changing **one hyperparameter at a time** (dropout or weight decay) on the exact same train/validation split to measure what genuinely improves generalization.

## What We Are Trying to Achieve
- Run a fair baseline alongside two single-variable experiments (`dropout_only` and `weight_decay_only`) using the exact same random seed and data split.
- Track training loss, training accuracy, validation loss, and validation accuracy every epoch.
- Use `ReduceLROnPlateau` learning-rate scheduling and early stopping to keep training stable.
- Save a side-by-side experiment CSV, learning-curve comparison plot, and the best validation checkpoint (`artifacts/best_experiment.pt`) without touching the reserved test set.

## Run from the repository root (with `week4/.venv` active)

```bash
python week4/chapter-02-training-and-generalization/mini-project/experiment.py
```

Outputs written to the ignored `artifacts/` folder:
- `experiment_results.csv`: baseline vs regularized validation scores.
- `experiment_curves.png`: side-by-side training and validation loss curves.
- `best_experiment.pt`: weights and config of the winning validation run.

For the guided student exercise, see [lab2_controlled_experiment.md](../lab2_controlled_experiment.md).
