# Data Folder (CIFAR-10)

`05_mini_cifar10_transfer.py` downloads the CIFAR-10 image dataset into this folder on first run (`download=True`) and builds small, balanced train/validation/test subsets for CPU-friendly transfer learning.

Downloaded dataset files are ignored by Git (`.gitignore`) so large binary files stay out of the repository.
