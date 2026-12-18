# Lab 4: DecisionLab Depth Experiment & Blank-File Exit Check (Class 2C)

## Part A: DecisionLab Depth & Model Arena (20 minutes)
> QuickBite wants to know whether a Decision Tree or Random Forest beats Logistic Regression on the exact same late-delivery validation split.

**Starting Point:** Run `01_decision_tree_basics.py` and `02_random_forest_and_model_arena.py` (one demo at a time) first.

### Tasks
1. Create `my_labs/lab4_decision_lab.py` (or start from `03_mini_decision_lab.py`).
2. Use the exact stratified 180 / 60 / 60 split on `week3/day1/04_trees_and_random_forest/data/delivery_late.csv` (`random_state=42`).
3. Loop over `max_depth in [1, 2, 3, 4, 5, None]` and record **both Training F1 and Validation F1** for each depth.
   - Which depth underfits? Which depth overfits? Which depth wins on validation?
4. Compare `DummyClassifier`, `LogisticRegression(max_iter=1000)`, your winning `DecisionTreeClassifier`, and `RandomForestClassifier(n_estimators=100, random_state=42)` on the exact same validation split.
5. Print the validation rows where `LogisticRegression` and your winning `DecisionTreeClassifier` disagree, and write one sentence explaining why two models with similar F1 can disagree on a specific order.

### Check Your Work (Part A)
- At `max_depth=1`: Train F1 = **0.00**, Val F1 = **0.00**.
- At `max_depth=3`: Train F1 = **0.65**, Val F1 = **0.46**.
- At `max_depth=None`: Train F1 = **1.00**, Val F1 = **0.42**.
- `LogisticRegression` default validation F1 = **0.50**.

---

## Part B: Independent Blank-File Exit Check (10 minutes)
> A print shop needs to estimate wait time (`wait_mins`) at **submission time** using `week3/day1/04_trees_and_random_forest/data/print_jobs.csv`.

Start from a **completely blank Python file** (`my_labs/exit_check_print_jobs.py`) and complete all 5 steps:
1. Load `print_jobs.csv` and inspect shape, missing values, and exact duplicates.
2. State in comments: which columns are safe at submission (`pages`, `jobs_ahead`), which column is a record ID (`job_id`), and which column is **future leakage** (`elapsed_seconds`, recorded only after the job finishes).
3. Split once into train / validation / sealed test (`random_state=42`).
4. Compare `DummyRegressor(strategy="median")`, `LinearRegression()`, and `DecisionTreeRegressor(max_depth=3, random_state=42)` using **validation MAE in minutes**.
5. Print the single largest validation miss and explain what the customer would experience. Keep test rows sealed!
