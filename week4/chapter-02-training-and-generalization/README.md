# Chapter 2 · Deep Learning Training & Generalization

**Learning outcome:** improve training stability, diagnose underfitting/overfitting and select a model using validation data.

## Lessons
1. `lessons/01_train_validation.py` · split rows before model fitting.
2. `lessons/02_overfitting_demo.py` · compare train and validation scores as model depth changes.
3. `lessons/03_regularization.py` · dropout and training/evaluation mode.
4. `lessons/04_checkpointing.py` · save and restore a checkpoint with its configuration.
5. `lessons/05_batch_norm_augmentation_imbalance.py` · batch normalization, image augmentation and class imbalance.
6. `lessons/06_learning_rate_scheduling.py` · ReduceLROnPlateau and StepLR.

## Mini-project · Controlled MNIST experiments

Run `python week4/chapter-02-training-and-generalization/mini-project/experiment.py`.

It uses one fixed training/validation split and compares a baseline with dropout-only and weight-decay-only runs. It records training and validation loss, applies early stopping and a learning-rate scheduler, saves an experiment table and learning curves, and selects the best checkpoint using validation accuracy. The final MNIST test set remains unopened in this experiment.

**Student task:** write a hypothesis before each run. Explain which setting changed and whether the validation result supports the hypothesis.
