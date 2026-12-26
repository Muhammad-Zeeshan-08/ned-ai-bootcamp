# Chapter 3 · CNNs, Transfer Learning & Pretrained Models

**Learning outcome:** explain image tensor shapes, convolution, stride, padding, pooling and feature hierarchies; adapt a pretrained vision model to a small supervised task.

## Key ideas

- **Channels:** separate image planes, such as red, green and blue for an RGB image.
- **Convolution filter/kernel:** a small grid of learned values that slides across an image and calculates feature responses.
- **Stride:** how many pixels the filter moves at each step.
- **Padding:** extra border values added around an image so filters can cover edge pixels and output dimensions can be controlled.
- **Feature map:** the grid of responses produced by applying a filter.
- **Pooling:** a downsampling operation that summarizes local regions, often reducing height and width.
- **Feature hierarchy:** early layers often respond to edges and simple patterns; deeper layers combine them into more complex shapes and parts.
- **Transfer learning:** reuse parameters learned by a model on a previous dataset, then adapt the model to a new task.
- **Frozen backbone:** a pretrained feature extractor whose parameters are not updated during the first training stage.
- **Fine-tuning:** unfreeze selected pretrained layers and continue training them on the new task.

## Lessons

Run from the repository root:

1. `python week4/day1/03_cnns/01_image_tensors.py`: inspect batch, channel, height and width dimensions, normalization and batching.
2. `python week4/day1/03_cnns/02_convolutions.py`: compare convolution output shapes for different stride and padding values.
3. `python week4/day1/03_cnns/03_feature_maps.py`: follow feature-map shapes through a small CNN and inspect max pooling.
4. `python week4/day1/03_cnns/04_transfer_learning.py`: load pretrained ResNet18 weights, inspect their recommended transforms, freeze the backbone, replace the classifier and optionally unfreeze the final block.

The first pretrained-model run downloads weights. The `weights.transforms()` helper supplies the preprocessing expected by those exact weights; use it consistently for inference.

## Mini-project · CIFAR-10 transfer learning

**What is CIFAR-10?** CIFAR-10 (Canadian Institute For Advanced Research, 10 classes) is a classic benchmark dataset of 60,000 small 32 × 32 RGB color photos across 10 everyday object categories: `airplane`, `automobile`, `bird`, `cat`, `deer`, `dog`, `frog`, `horse`, `ship`, and `truck`. In class we use a balanced offline subset (120 train/validation + 30 test images per class) so training works offline on CPU laptops.

Run:

```bash
python week4/day1/03_cnns/05_mini_cifar10_transfer.py
```

The script adapts pretrained ResNet18 to ten CIFAR-10 classes. It creates balanced training, validation and test subsets, applies training augmentation only to training images, uses the pretrained weights' normalization, trains a new classifier head and optionally fine-tunes the last block with `--fine-tune`. It selects a checkpoint using validation accuracy, evaluates the held-out test subset once, and saves a learning curve, class-wise report, confusion matrix and prediction CSV.

For a smaller CPU run:

```bash
python week4/day1/03_cnns/05_mini_cifar10_transfer.py --per-class 10 --epochs 1
```

Outputs are written to the ignored `artifacts/` folder. The sample is deliberately small; results are for learning, not benchmarking.

**Data note:** review CIFAR-10's dataset terms before reusing images outside the classroom. Do not upload private student images.
