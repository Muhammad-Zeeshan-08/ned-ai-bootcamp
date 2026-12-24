# Lab 2: Run a Controlled Generalization Experiment (Class 2)

## Problem Statement
> Your team's first neural network reaches 99% training accuracy on a small handwritten-digit subset, but its validation accuracy stalls and validation loss starts rising. Before touching the held-out test set, you must run a disciplined experiment changing **one setting at a time** (dropout, weight decay, or learning-rate schedule), save the best validation checkpoint, and prove whether generalization actually improved.

**Goal:** Diagnose overfitting from learning curves, run a fair controlled experiment on the exact same train/validation split, and reload the best saved checkpoint cleanly.
**Time Box:** 20 to 25 minutes.
**Starting Point:** Run `lessons/01_train_validation.py` through `lessons/06_learning_rate_scheduling.py` and `mini-project/experiment.py` first.

---

## Step-by-Step Tasks

1. Copy `week4/chapter-02-training-and-generalization/mini-project/experiment.py` to `my_labs/lab2_controlled_experiment.py`.
2. **Write your hypothesis first:**
   - Before editing any code, predict which single change (`dropout=0.25`, `weight_decay=1e-3`, or `StepLR`) will reduce the gap between training loss and validation loss on the small dataset.
3. **Add one new experiment run to the comparison list:**
   - Keep the exact same random seed, data split, and epoch count.
   - Add a run named `"dropout_plus_decay"` that combines `dropout=0.25` and `weight_decay=1e-4` (or test `lr=0.0005` with AdamW).
4. **Verify checkpoint restoration:**
   - At the end of the script, load the saved best checkpoint (`torch.load(..., map_location="cpu", weights_only=True)`), restore `model.load_state_dict(checkpoint["state_dict"])`, call `model.eval()`, and print the saved `epoch` and `validation_accuracy`.
5. **Compare your experiment table:**
   - Check which run achieved the lowest validation loss and smallest train/validation accuracy gap.

---

## Check Your Work
- Did every run use the exact same train/validation split and random seed?
- Does your printed experiment table clearly show training loss, validation loss, and validation accuracy side by side?
- Did reloading the saved best checkpoint succeed without any missing-key or shape errors?

<details>
<summary>Instructor Reference Solution (Key Additions)</summary>

```python
# Add a new controlled configuration using the exact same split and seed:
# ExperimentConfig(name="dropout_plus_decay", dropout=0.25, weight_decay=1e-4, learning_rate=1e-3)

# Verify best checkpoint restoration after training:
saved = torch.load(best_checkpoint_path, map_location="cpu", weights_only=True)
print(
    f"Restored best checkpoint from epoch {saved['epoch']} "
    f"with validation accuracy {saved['validation_accuracy']:.3f}"
)
```

</details>
