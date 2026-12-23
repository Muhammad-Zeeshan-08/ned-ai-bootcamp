# Chapter 3 · CNNs, Transfer Learning & Pretrained Models

**Learning outcome:** explain image tensor shapes, convolution, pooling and feature hierarchies; use a pretrained vision backbone for a small supervised task.

## Lessons
1. `lessons/01_image_tensors.py` · channels, height, width, batching and normalization.
2. `lessons/02_convolutions.py` · filters, stride, padding and feature maps.
3. `lessons/03_feature_maps.py` · pooling and changing feature-map shapes.
4. `lessons/04_transfer_learning.py` · pretrained ResNet18, frozen backbone and fine-tuning.

## Mini-project · CIFAR-10 transfer learning

Run `python week4/chapter-03-cnns/mini-project/train.py`.

The script loads pretrained ResNet18 weights, uses the official weights' inference transforms, trains a new classifier head and optionally fine-tunes the last block with `--fine-tune`. It compares against a balanced majority baseline, selects by validation accuracy, evaluates a held-out test subset once, and saves class-wise metrics, a confusion matrix and example predictions.

A small balanced sample keeps the exercise manageable. CUDA is used when available; CPU is supported with a smaller `--per-class` value and one epoch.

**Data note:** CIFAR-10 is used for teaching. Review the dataset terms before reusing images outside the classroom. Do not upload private student images.
