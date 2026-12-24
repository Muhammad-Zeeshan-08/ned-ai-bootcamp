# Chapter 2 · Deep Learning Training & Generalization

**Learning outcome:** diagnose underfitting and overfitting, improve training stability, and select a model using validation data rather than the test set.

## Key ideas

- **Training set:** examples used to calculate gradients and update model parameters.
- **Validation set:** separate examples used to compare settings, monitor generalization and choose a checkpoint.
- **Test set:** held-out examples used for a final evaluation after model choices are complete.
- **Underfitting:** the model is too limited or insufficiently trained to learn the useful pattern; training and validation performance are both poor.
- **Overfitting:** the model fits training examples much better than unseen validation examples.
- **Regularization:** techniques such as dropout and weight decay that can reduce overfitting.
- **Early stopping:** stop training when validation performance has stopped improving.
- **Checkpoint:** a saved snapshot of model parameters and configuration.
- **Learning-rate scheduler:** a rule that changes the optimizer's step size during training.

## Lessons

Run from the repository root, in order:

1. `python week4/chapter-02-training-and-generalization/lessons/01_train_validation.py` — split Iris examples into training and validation sets. The output shows their shapes and class counts; stratification keeps class proportions similar.
2. `python week4/chapter-02-training-and-generalization/lessons/02_overfitting_demo.py` — compare a shallow and deep decision tree. Read training and validation accuracy together to spot underfitting and overfitting.
3. `python week4/chapter-02-training-and-generalization/lessons/03_regularization.py` — observe how Dropout behaves in `train()` and `eval()` modes. This is a behaviour demonstration, not a training run.
4. `python week4/chapter-02-training-and-generalization/lessons/04_checkpointing.py` — save a model's `state_dict` and configuration, recreate the architecture and restore the parameters.
5. `python week4/chapter-02-training-and-generalization/lessons/05_batch_norm_augmentation_imbalance.py` — inspect batch normalization, a label-preserving image flip and weighted sampling.
6. `python week4/chapter-02-training-and-generalization/lessons/06_learning_rate_scheduling.py` — compare a validation-loss scheduler with a fixed-epoch scheduler.

Each script prints the values or shapes it is demonstrating. Read its opening docstring and comments before changing the code.

## Mini-project · Controlled MNIST experiments

Run:

```bash
python week4/chapter-02-training-and-generalization/mini-project/experiment.py
```

The script uses the same small training/validation split for a baseline, a dropout-only run and a weight-decay-only run. It records training and validation loss, uses a learning-rate scheduler and early stopping, saves a comparison table and learning curves, and selects the best checkpoint using validation accuracy. It does not use the held-out MNIST test set to select a model.

Outputs are written to `mini-project/artifacts/` (ignored by Git). Compare the table and curves; do not assume a setting helped just because training loss decreased.

**Student task:** write a hypothesis before each run. Change one setting at a time and explain whether the validation results support the hypothesis.
