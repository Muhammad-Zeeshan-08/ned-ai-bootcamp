# Lab 7: Save, Validate, Reload & Audit (Class 4)

**Time Box:** 25 minutes.
**Starting Point:** Run `01_train_save_and_predict.py` and `02_responsible_ml_audit.py` first.

## Tasks
1. In `01_train_save_and_predict.py`, add a 4th test row to `incoming_rows` with `credit_score=250` and verify Pydantic rejects it cleanly.
2. Add a `batch_predict.py` script in `my_labs/` that loads `artifacts/loan_pipeline.joblib` in a **brand-new Python process** without calling `.fit()` and prints predictions for 3 valid applicants.
3. Write a 5-line mini Model Card in comments covering: intended use, training data, chosen metric, one subgroup/fairness risk, and when NOT to use this model.
