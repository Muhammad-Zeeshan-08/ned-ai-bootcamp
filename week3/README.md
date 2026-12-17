# Week 3 · From predicting home prices to discovering shopper groups

In Week 2 you could ask “Which homes look like this one?” Now cover the price column. How would you advise a seller who has no price yet?

Open the [ML Playground](../playground/ml/index.html) locally in a browser. The interactive lessons work offline. Each numbered folder below is **one chapter with one mini project**. The screens in each explorer are small steps inside that chapter.

**Start here** · [Five-class teaching map and curriculum audit](MODULE_3_AUDIT.md) · [Class 2 companion notebook](Module_3_Companion.ipynb) · [ChurnGuard project brief](day2/CLASS-5-PROJECT-BRIEF.md)

## Weekend teaching route

Use one short experiment per class. Each chapter has a complete app for practice. Students can choose one to extend for their portfolio after class.

| Day | Live activity | What students should explain |
| --- | --- | --- |
| [Day 1 · Saturday](day1/README.md) | Chapters 01–06 · Build a baseline, predict a price, then compare a tree and a forest | How to choose a metric and spot underfitting or overfitting on new examples |
| [Day 2 · Sunday](day2/README.md) | Chapters 07–12 · Change units, group shoppers, rotate validation folds, serve and audit a pipeline | Why scaling matters and how to choose settings without looking at test answers |

The original Module 3 plan puts feature engineering, clustering and tuning in Class 3. This two-day route moves that block to Sunday to shorten Saturday. Leave room on Sunday for reproducibility, inference and the TA project. Chapter 11 connects the fitted pipeline to a FastAPI service and Streamlit. Chapter 12 checks how the model behaves on new homes.

## Day 1 · Learn and evaluate

| Chapter | Start with | Practice project |
| --- | --- | --- |
| [01 · ML foundations](day1/01_ml_foundations/README.md) | Place ML within AI, guess a price, separate clues from answers and check a rule fairly | Leakage Detective |
| [02 · Linear regression](day1/02_linear_regression/README.md) | Move a line, explain MAE, MSE, RMSE and R² and let the computer adjust it | PlotPrice |
| [03 · Logistic regression](day1/03_logistic_regression/README.md) | Label past homes, compare a line with a probability curve and choose a calling strategy | BudgetCheck |
| [04 · Decision trees](day1/04_decision_trees/README.md) | Build a rental checklist, learn splits and trace a prediction | LoanLens |
| [05 · Model evaluation](day1/05_model_evaluation/README.md) | Count mistakes, measure precision and recall, and compare models with F1 | Model Arena |
| [06 · Random forest](day1/06_random_forest/README.md) | Sample homes, vary clues and compare voting with averaging | HomeVote |

## Day 2 · Prepare and improve

| Chapter | Start with | Practice project |
| --- | --- | --- |
| [07 · Feature engineering and scaling](day2/07_feature_engineering/README.md) | Select and create clues, encode names and compare Min-Max with standardization | FeatureLab |
| [08 · K-Means clustering](day2/08_kmeans/README.md) | Group shoppers by hand, move centres and use scaling, elbow and silhouette to compare choices | ShopperIQ |
| [09 · Cross-validation and model tuning](day2/09_model_tuning/README.md) | Compare GridSearchCV and RandomizedSearchCV on matching folds | Model Tuner |
| [10 · ColumnTransformer and Pipeline](day2/10_pipelines/README.md) | Prepare mixed columns and reuse the same steps on new rows | Pipeline Studio |
| [11 · Training and inference](day2/11_model_inference/README.md) | Save and load a fitted pipeline with Joblib and validate prediction requests | PricePoint |
| [12 · Reproducibility and responsible use](day2/12_model_inspector/README.md) | Shuffle features, inspect group errors, distinguish two kinds of drift and document limitations | Model Inspector |

## Module project · ChurnGuard

[Student starter and step-by-step guide](day2/13_churnguard_starter/README.md) · [TA brief and rubric](day2/CLASS-5-PROJECT-BRIEF.md)

Connect the 12 chapters in one telecom support dashboard. Students compare models on synthetic accounts, select a review threshold and defend their decisions using unseen examples.

## Set up once

From the repository root with Python 3.12, create an environment and install the classroom packages.

```bash
python3 -m venv week3/.venv
source week3/.venv/bin/activate
python -m pip install -r week3/requirements.txt
```

On Windows PowerShell use `py -3.12 -m venv week3/.venv` and `week3\.venv\Scripts\Activate.ps1` for the first two commands. Then run the same install command.

## Run the Class 2 notebook

Use the [companion notebook](Module_3_Companion.ipynb) after the regression and evaluation activities. It includes a copy of the 20 PlotPrice listings, worked outputs and a student response section. Use a new copy for each class.

- **Local JupyterLab** · In the activated Week 3 environment, run the commands below from the repository root. Pick the Python 3 kernel. Use **Shift + Enter** one cell at a time or restart the kernel and run all cells to check your work.
- **Colab** · Upload just the notebook to [Google Colab](https://colab.research.google.com/). Select a Python runtime. The data is embedded. Save your own copy and download the completed notebook for submission.

```bash
python -m pip install -r week3/requirements-notebook.txt
python -m jupyterlab week3/Module_3_Companion.ipynb
```

The notebook packages are optional for the Streamlit projects. A full run creates two charts and a worked error analysis. The final markdown cell is for your own interpretation.

## How to learn each chapter

1. Make a guess in the explorer before checking it. Explain one example to a partner.
2. Open the numbered Python files in order. Predict the output, run the file, then change one number. The terminal shows the same arithmetic as the browser.
3. Build your version in a new file named `my_app.py` inside the chapter. Start with one working calculation. Add one control and one check at a time. The lab includes checkpoints. Use the provided app as a worked reference.
4. For Chapter 11 start the [FastAPI service](day2/11_model_inference/README.md) first. For Chapter 12 run `python 01_prepare.py` first. Then run `python -m streamlit run my_app.py` from the chapter folder. Press Ctrl+C to stop. Use the [portfolio guide](../PORTFOLIO.md) to document your own change and a failure case.

From the repository root, run `python -m pytest -q week3/day1 week3/day2` to check the reference calculations and all twelve apps.

## Why the numbers change

The first four prices are deliberately perfect. A second street adds variation and stays with us through the regression lesson. PlotPrice then uses 20 fictional Karachi listings from the cleaned Week 2 exercise. We learn a fresh rule for this different sample. All prices are **millions of PKR**. These tiny datasets teach the process and cannot establish real market values.

BudgetCheck introduces 44 separate fictional homes to explore a fixed PKR 20 million budget. We deliberately include different prices at the same size so that students can see uncertainty.

ShopperIQ switches to a fictional shop. Its playground uses six shoppers, then twelve. The app uses 36 summaries from a shared 90-day period and measures spending in PKR.
