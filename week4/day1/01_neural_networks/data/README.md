# Data Folder (MNIST Classroom Subset)

Contains `mnist_classroom_subset.zip` (`12,000` training digits + `2,000` test digits, compressed `~2.2 MB`).

- `05_mini_digit_classifier.py` automatically unzips this archive with Python's built-in `zipfile` module (works identically on Windows, macOS, and Linux, 100% offline).
- You can also extract it manually on Windows (right-click -> **Extract All...**, or PowerShell: `Expand-Archive mnist_classroom_subset.zip -DestinationPath .`).
- Extracted `.npz` files stay ignored by Git.
