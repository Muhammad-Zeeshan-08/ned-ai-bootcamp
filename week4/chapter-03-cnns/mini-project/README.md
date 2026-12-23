# Chapter 3 Mini-project · CIFAR-10 Transfer Learning

Run from the repository root:

```bash
python week4/chapter-03-cnns/mini-project/train.py
# Optional: unfreeze the last ResNet block and fine-tune it.
python week4/chapter-03-cnns/mini-project/train.py --fine-tune
```

The first run downloads CIFAR-10 and pretrained ResNet18 weights. The script uses the preprocessing transform supplied by the selected pretrained weights. It selects balanced train/validation/test subsets, compares with a majority-class baseline, chooses the checkpoint using validation accuracy, then evaluates the held-out test subset once.

It saves a learning curve, confusion matrix and prediction CSV under the ignored `artifacts/` directory. Reduce `--per-class` and `--epochs` for a CPU-only classroom machine.
