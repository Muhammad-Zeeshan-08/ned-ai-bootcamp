# Lab 1: Build and Inspect a Handwritten-Digit MLP (Class 1)

## Problem Statement
> A postal sorting office wants to read handwritten postal digits (0 to 9) from scanned envelopes. Before deploying any neural network, the engineering team needs a small, reproducible PyTorch baseline that compares a trained Multilayer Perceptron (MLP) against a majority-class baseline, plots training and validation loss curves, and verifies how learning rate and hidden layer size change learning behavior.

**Goal:** Practice creating PyTorch tensors, building an `nn.Module` MLP, running a clean training/validation loop, and observing how learning rate and model size affect accuracy and loss.
**Time Box:** 20 to 25 minutes.
**Starting Point:** Run `lessons/01_tensors.py` through `lessons/04_training_loop.py` and `mini-project/train.py` first.

---

## Step-by-Step Tasks

1. Copy `week4/chapter-01-neural-networks/mini-project/train.py` to `my_labs/lab1_mlp_digits.py` (create `my_labs/` if needed).
2. **Inspect one batch before training:**
   - Right after creating `train_loader`, fetch one batch (`images, labels = next(iter(train_loader))`).
   - Print `images.shape`, `images.dtype`, `labels.shape`, and the first 5 label values so you confirm the `[batch, 1, 28, 28]` input contract before training starts.
3. **Run the default baseline and record your numbers:**
   - Run `python my_labs/lab1_mlp_digits.py`.
   - Record the majority-class baseline accuracy, best validation accuracy, and held-out test accuracy from the printed summary and `artifacts/run_config.json`.
4. **Test two controlled changes (one at a time):**
   - Change the hidden layer size from `128` to `32` (keep learning rate and seed fixed). Re-run and compare validation accuracy.
   - Restore hidden size to `128`, then test a very high learning rate (for example, `0.5`) versus a very small one (`0.0001`). Observe what happens to the loss curve.
5. **Write a short 3-line summary** at the bottom of your terminal notes explaining:
   - Did the MLP beat the majority-class baseline?
   - What happened when the learning rate was too large or too small?

---

## Check Your Work
- Does `images.shape` print `torch.Size([64, 1, 28, 28])` (or your chosen batch size)?
- Does your default MLP clearly beat the ~10% majority-class baseline on validation and test data?
- Did `artifacts/learning_curve.png` and `artifacts/run_config.json` update after each run?

<details>
<summary>Instructor Reference Solution (Key Additions)</summary>

```python
# Right after train_loader is created:
sample_images, sample_labels = next(iter(train_loader))
print("Batch image shape:", sample_images.shape, "dtype:", sample_images.dtype)
print("Batch label shape:", sample_labels.shape, "first 5 labels:", sample_labels[:5].tolist())

# Controlled experiments via CLI flags or constants:
# 1. Smaller hidden size: hidden_size = 32
# 2. High learning rate:  learning_rate = 0.5   (loss oscillates or stalls)
# 3. Low learning rate:   learning_rate = 0.0001 (loss drops very slowly)
```

</details>
