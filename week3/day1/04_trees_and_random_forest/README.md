# Section 04: Decision Trees, Random Forests & Generalization (DecisionLab)

**Domain:** QuickBite late-delivery warnings (`delivery_late.csv`) + independent print-shop exit check (`print_jobs.csv`)
**Mini-Project:** DecisionLab Model Arena CLI

## Learning Objectives
1. Fit a `DecisionTreeClassifier` and read its learned rules with `export_text()`.
2. Separate **model hyperparameters** (`max_depth`, `n_estimators`) from **learned parameters** (split features, thresholds, leaf classes) and **experiment settings** (`test_size`, `random_state`, `stratify`).
3. Record **training vs validation F1** on fixed rows to diagnose underfitting (`max_depth=1`) and overfitting (`max_depth=None`).
4. Explain how `RandomForestClassifier` averages tree probabilities, swap 4 models in one clean loop, and preview 5-fold cross-validation.

## Files in This Folder
- `01_decision_tree_basics.py`: 2 demos (`export_text()` rules and `max_depth` underfitting/overfitting experiment).
- `02_random_forest_and_model_arena.py`: 3 demos (forest probability averaging, 4-model fair arena, 5-fold CV preview).
- `03_mini_decision_lab.py`: Interactive + `--demo` DecisionLab CLI.
- `lab4_decision_lab.md`: 20-minute DecisionLab lab + 10-minute blank-file exit check on `print_jobs.csv`.
- `data/delivery_late.csv` & `data/print_jobs.csv`: Exact datasets matching Saturday slides.

## Quick Run Commands (from repo root)
```bash
# First-time setup (install Week 3 packages into your active .venv)
pip install -r week3/requirements.txt

# Uncomment one demo at a time inside main()
python week3/day1/04_trees_and_random_forest/01_decision_tree_basics.py
python week3/day1/04_trees_and_random_forest/02_random_forest_and_model_arena.py

# Run the DecisionLab Arena CLI
python week3/day1/04_trees_and_random_forest/03_mini_decision_lab.py --demo
python week3/day1/04_trees_and_random_forest/03_mini_decision_lab.py
```

**Next:** Continue to Day 2 (Pipelines, K-Means Clustering, Saved Models, Fairness & DeliveryIQ) in [week3/day2](../../day2/README.md).
