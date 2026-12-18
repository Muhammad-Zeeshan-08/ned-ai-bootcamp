# Week 3 · From predicting home prices to discovering shopper groups

In Week 2 you could ask “Which homes look like this one?” Now cover the price column. How would you advise a seller who has no price yet?

Open the [ML Playground](../playground/ml/index.html) locally in a browser. The interactive lessons work offline. Each numbered folder below is **one chapter with one mini project**. The screens in each explorer are small steps inside that chapter.

**Start here** · [Five-class teaching map and curriculum audit](MODULE_3_AUDIT.md) · [Day 1 Saturday](day1/README.md) · [Day 2 Sunday](day2/README.md) · [DeliveryIQ Starter](day2/08_deliveryiq_starter/README.md)

## Weekend teaching route

Use one short experiment per class. Each chapter has a complete app for practice. Students can choose one to extend for their portfolio after class.

| Day | Live activity | What students should explain |
| --- | --- | --- |
| [Day 1 · Saturday](day1/README.md) | Sections 01 to 04 · Pizza fit, Leakage Detective, Student Score Predictor, Student Pass/Fail, Loan Approval | How parameters are learned, how to prevent leakage, and how to compare models honestly on validation |
| [Day 2 · Sunday](day2/README.md) | Sections 05 to 08 · Preprocessing, Pipelines, K-Means, Joblib, Responsible ML & DeliveryIQ | Why scaling/pipelines prevent leakage and how to ship & audit a saved model |

## Day 1 · Learn and evaluate

| Section | Start with | Mini-Project |
| --- | --- | --- |
| [01 · ML foundations](day1/01_ml_foundations/README.md) | 2-parameter pizza model, `.fit()`, 80/20 & 60/20/20 splits, baselines and leakage | Leakage Detective |
| [02 · Linear regression](day1/02_linear_regression/README.md) | Multi-feature `w*x + b`, messy CSV cleaning, zero-leakage median fill & MAE/MSE/RMSE/R² | Student Score Predictor (CLI + Streamlit) |
| [03 · Logistic regression](day1/03_logistic_regression/README.md) | Stratified splits, `classes_`, probabilities, accuracy trap, confusion matrix and cutoffs | Student Pass/Fail (CLI + Streamlit) |
| [04 · Trees and random forests](day1/04_trees_and_random_forest/README.md) | `export_text()`, `max_depth` underfitting/overfitting, Random Forest voting and 4-model comparison | Loan Approval (Streamlit) + Exit Check |

## Day 2 · Prepare, ship & audit

| Section | Start with | Deliverable |
| --- | --- | --- |
| [05 · Features, pipelines & tuning](day2/05_features_pipelines_and_tuning/README.md) | `SimpleImputer`, `OneHotEncoder`, `StandardScaler`, `ColumnTransformer`, `Pipeline`, `GridSearchCV` | Lab 5 Pipeline |
| [06 · K-Means clustering](day2/06_kmeans_clustering/README.md) | Unsupervised learning (no `y`), scaling sensitivity, Elbow & Silhouette | Lab 6 Shopper Segments |
| [07 · Inference & responsible ML](day2/07_inference_and_responsible_ml/README.md) | `joblib` save/load, Pydantic validation, permutation importance, fairness, PII & drift | Lab 7 Audit & Model Card |
| [08 · DeliveryIQ starter](day2/08_deliveryiq_starter/README.md) | 150-minute Class 5 TA Sprint: 4-file repo (`pipeline.py`, `train.py`, `predict.py`, `app.py`) | DeliveryIQ App |

## Set up once

From the repository root with Python 3.12, create an environment and install the classroom packages.

```bash
python3 -m venv week3/.venv
source week3/.venv/bin/activate
python -m pip install -r week3/requirements.txt
```

On Windows PowerShell use `py -3.12 -m venv week3/.venv` and `week3\.venv\Scripts\Activate.ps1` for the first two commands. Then run the same install command.

## How to learn each chapter

1. Make a guess in the explorer before checking it. Explain one example to a partner.
2. Open the numbered Python files in order. Predict the output, run the file, then change one number. The terminal shows the same arithmetic as the browser.
3. Build your version in a new file named `my_app.py` inside the chapter. Start with one working calculation. Add one control and one check at a time. The lab includes checkpoints. Use the provided app as a worked reference.
4. For Chapter 11 start the [FastAPI service](day2/11_model_inference/README.md) first. For Chapter 12 run `python 01_prepare.py` first. Then run `python -m streamlit run my_app.py` from the chapter folder. Press Ctrl+C to stop. Use the [portfolio guide](../PORTFOLIO.md) to document your own change and a failure case.

From the repository root, run `python -m pytest -q week3/day2/08_deliveryiq_starter/tests` to verify the Class 5 starter tests.

## Why the numbers change

The first four prices are deliberately perfect. A second street adds variation and stays with us through the regression lesson. PlotPrice then uses 20 fictional Karachi listings from the cleaned Week 2 exercise. We learn a fresh rule for this different sample. All prices are **millions of PKR**. These tiny datasets teach the process and cannot establish real market values.

BudgetCheck introduces 44 separate fictional homes to explore a fixed PKR 20 million budget. We deliberately include different prices at the same size so that students can see uncertainty.

ShopperIQ switches to a fictional shop. Its playground uses six shoppers, then twelve. The app uses 36 summaries from a shared 90-day period and measures spending in PKR.
