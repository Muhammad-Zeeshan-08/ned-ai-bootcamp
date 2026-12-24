# Data Folder (CIFAR-10 Classroom Subset)

Contains `cifar10_classroom_subset.zip` (balanced `1,200` train/val images + `300` held-out test images across all 10 CIFAR-10 classes, compressed `~3.5 MB`).

- `05_mini_cifar10_transfer.py` automatically unzips this archive with Python's built-in `zipfile` module (works identically on Windows, macOS, and Linux, 100% offline).
- You can also extract it manually on Windows (right-click -> **Extract All...**, or PowerShell: `Expand-Archive cifar10_classroom_subset.zip -DestinationPath .`).
- Extracted `.npz` files stay ignored by Git.
