# Data Folder (MNIST Classroom Subset)

Contains `mnist_classroom_subset.zip` (`12,000` training digits, compressed `~2.2 MB`).

- `07_mini_experiment.py` automatically unzips this archive with Python's built-in `zipfile` module (works identically on Windows, macOS, and Linux, 100% offline) and uses a fixed `10,000 / 2,000` train/validation split across every experiment.
- You can also extract it manually on Windows (right-click -> **Extract All...**, or PowerShell: `Expand-Archive mnist_classroom_subset.zip -DestinationPath .`).
- Extracted `.npz` files stay ignored by Git.
