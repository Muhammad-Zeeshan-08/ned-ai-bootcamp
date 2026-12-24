# Lab 3: Adapt a Pretrained ResNet18 Classifier (Class 3)

## Problem Statement
> A logistics warehouse wants to sort photos into 10 object categories (CIFAR-10 classes such as airplane, truck, ship, and dog), but only has a few dozen labeled images per class and a CPU laptop. Training a deep CNN from scratch would overfit and take hours. Your task is to freeze a pretrained ResNet18 backbone, train a small 10-class linear head with matching pretrained transforms, inspect per-class errors, and save the best checkpoint for Class 5.

**Goal:** Practice image tensor shapes (`[B, C, H, W]`), pretrained preprocessing transforms, frozen-backbone transfer learning, class-wise evaluation, and error inspection.
**Time Box:** 20 to 25 minutes.
**Starting Point:** Run `lessons/01_image_tensors.py` through `lessons/04_transfer_learning.py` first.

---

## Step-by-Step Tasks

1. Run the Chapter 3 mini-project in CPU-friendly mode from the repository root:
   ```bash
   python week4/chapter-03-cnns/mini-project/train.py --per-class 10 --epochs 1
   ```
2. **Verify trainable vs frozen parameter counts:**
   - Open `week4/chapter-03-cnns/mini-project/train.py` and locate where `param.requires_grad = False` is set and `model.fc` is replaced.
   - Check the printed trainable parameter count: only the final linear head (`512 * 10 + 10 = 5,130` parameters) should train while the ~11M backbone parameters stay frozen.
3. **Inspect class-wise performance and failure cases:**
   - Look at the per-class accuracy output and confusion details.
   - Identify the **easiest class** (highest accuracy) and the **hardest class** (lowest accuracy), and note one likely visual confusion pair (for example, `cat` vs `dog` or `automobile` vs `truck`).
4. **Scale up slightly (optional if time/CPU allows):**
   - Re-run with `--per-class 30 --epochs 2` and record how validation accuracy changes compared to the 10% majority-class baseline.
5. **Confirm your Class 5 checkpoint exists:**
   - Verify `week4/chapter-03-cnns/mini-project/artifacts/resnet18_cifar10_best.pt` was created.

---

## Check Your Work
- Did you keep the exact `ResNet18_Weights.DEFAULT.transforms()` normalization on validation and test images (with no random augmentation on validation/test)?
- Does your model beat the 10% majority-class baseline even with a small subset?
- Can you explain why `model.fc` had to be replaced from 1,000 outputs to 10 outputs?

<details>
<summary>Instructor Reference Solution (Key Verification Snippet)</summary>

```python
# Confirm only the new 10-class head is trainable:
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Trainable parameters: {trainable_params:,} / {total_params:,}")
# Expected for ResNet18 with 10 classes: 5,130 / 11,181,642
```

</details>
