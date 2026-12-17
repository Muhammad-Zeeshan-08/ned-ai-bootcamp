# ChurnGuard · Can we spot a cancellation in time?

A customer used 70 GB last month and just 18 GB this month. They opened five support tickets. Should the support team offer a check-in? What if thousands of customers have similar signals?

**Churn** means a customer leaves. Your model scores active accounts for cancellation in the next 30 days. The score decides who enters a simulated review queue. It cannot tell whether a call will help. Work only with the 10,000 fictional accounts provided here.

[Project brief and marking guide](BRIEF.md) · [Data dictionary](data/README.md) · [Your workspace](workshop.py) · [Submission template](PORTFOLIO_TEMPLATE.md)

## First success in five minutes

Start in this folder. If you already activated the Week 3 Python 3.12 environment, skip the first two lines. Otherwise create an environment once.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python explore.py
python train.py
python predict.py
python -m pytest -q tests
python -m streamlit run web/app.py
```

On Windows PowerShell replace the first two commands with `py -3.12 -m venv .venv` and `.venv\Scripts\Activate.ps1`. Use the URL Streamlit prints. Stop with Ctrl+C before editing the project or training again.

**All three example scores are zero in the starter.** You have run a complete prediction workflow. The only competitor so far is a majority rule that predicts the most common answer for everyone. It has learned nothing about individual accounts. Visit Overview and Compare to see why this matters.

The course provides the data, training loop, dashboard, scoring tools and tests. Your decisions live in four functions in `workshop.py`. You will also change the dashboard, add a test, inspect mistakes and write your findings. Keep the files together when you copy the project. Each new training run replaces local results. Save important observations in your own notes.

## 1 · Decide what the system can know

Read the [field guide](data/README.md). Think of a photo taken today. The next 30 days have not happened yet. In [explore.py](explore.py), find the table where closure status perfectly matches the outcome. Explain why that apparent shortcut would fail tomorrow.

- **X** is the seven fields available today. **y** is the future answer, churn 1 or stay 0. ID identifies a row and region is reserved for checking outcomes. The target and closure reason never enter X.
- In [train.py](train.py), `split` uses 6,000 training rows, 2,000 validation rows for decisions and 2,000 test rows for the final check. Stratification keeps similar percentages of cancellations in each part. Seed 42 repeats the split. Inspect the first test in [tests](tests/test_churnguard.py) for the overlap check.
- Read the straight-line experiment. The line can predict below zero. Logistic regression bends the score into the 0–1 range. We want a classification score here. If we were estimating a monthly bill instead, a regression error in PKR would make sense.

**Write down** how an always-stay rule can be 75.55% accurate in training while catching zero cancellations.

## 2 · Turn usage into a clue

In `engineer`, add a column called `drop_gb` to the copy before returning it. Subtract current usage from previous usage. A decrease gives a positive number. A rise from 30 to 40 gives −10. This difference also works when previous usage is zero.

```bash
python -m pytest -q checkpoints.py -k test_1
```

The checkpoints are separate from the starter tests. Unfinished steps intentionally fail. Run them in order. Read the first failing assertion and fix your code before continuing.

## 3 · Give each column the right preparation

Replace the placeholder in `prepare`. Return an unfitted `ColumnTransformer`. A **transformer** learns how to change an input. The trainer will call fit for you.

1. Build a numeric sequence with `make_pipeline(SimpleImputer(strategy="median"), StandardScaler())`. The first step learns a typical fee to fill blanks. The second expresses each number relative to its training mean and spread.
2. Give this branch `NUMBERS + ["drop_gb"]`. Creating a feature without passing it along has no effect.
3. Add a second branch for `NAMES` with `OneHotEncoder(handle_unknown="ignore")`. It turns labels into indicator columns. The app separately rejects unsupported contracts to catch mistakes.

Each branch is a tuple like `("numbers", numeric_steps, numeric_columns)`. Supply a list of both tuples to `ColumnTransformer`. Leave fitting inside [the training pipeline](train.py) so validation rows cannot influence the median. Run `python -m pytest -q checkpoints.py -k test_2`.

## 4 · Hold a fair competition

In `candidates` keep Majority. Add the following dictionary entries. The left side is a display name. The right side holds a classifier and the settings to try.

| Name | Classifier | Settings |
| --- | --- | --- |
| Logistic | `LogisticRegression(max_iter=1000)` | `{}` for the default |
| Tree | `DecisionTreeClassifier(random_state=seed)` | `{"model__max_depth": [3, 6]}` |
| Forest, optional | `RandomForestClassifier(n_estimators=60, random_state=seed)` | Try two depths of your choice |

A tree asks a sequence of questions. A forest averages class probabilities across trees trained with different samples and feature choices. In `model__max_depth`, the first part names the pipeline step and the second names its setting.

Run `python -m pytest -q checkpoints.py -k test_3`, then `python train.py` and reopen Streamlit. GridSearchCV rotates three folds within training. It compares settings by F1 at each classifier's default decision rule and refits the best setting on the training rows. Compare shows the validation results at different thresholds. The starter still saves Majority until you edit `choose`.

## 5 · Choose the queue before seeing test answers

On Compare, select a learned model. Move the threshold from 50% to 30%. At 30%, a score of 0.32 enters the queue and 0.28 stays out. The slider explores the saved validation results. It never changes the saved decision.

| Question | What to examine |
| --- | --- |
| Who will get an unnecessary review? | False positives, people who stayed |
| Who slipped through? | False negatives, people who cancelled |
| How many flagged accounts actually cancelled? | Precision = true positives ÷ flagged accounts |
| How many cancellations did we find? | Recall = true positives ÷ all cancellations |
| How can we reward both? | F1 = twice the true positives divided by twice the true positives plus both kinds of mistakes |

In `choose(results)`, each row contains `name`, `threshold`, `precision`, `recall`, `f1`, `flagged` and confusion counts. Return one complete row. To start, `max(results, key=lambda row: row["f1"])` picks the highest F1. Decide how you would break a tie. Alternatively justify a review capacity, filter to eligible rows and describe what happens when no learned model fits.

Run `python -m pytest -q checkpoints.py -k test_4` and `python train.py`. Open `artifacts/validation.csv`. Save your choice, two candidate rows, expected queue size and rationale in your report. Avoid choosing a model just because the third decimal is higher.

## 6 · Test once and explain the mistakes

After the team agrees on the rule, stop Streamlit and run the following.

```bash
python train.py --final
python -m pytest -q tests checkpoints.py
python predict.py
python -m streamlit run web/app.py
```

The final command for training repeats the fixed selection procedure and evaluates the winner once on the reserved rows. Keep the same code, data and environment. Do not tune against test errors. If those errors influence another iteration, you need a new independent evaluation sample.

Open **Audit**. Explain one false alarm and one miss from `artifacts/errors.csv`. State what the model saw, the score, the true outcome and one fact you lack. Average F1 loss after shuffling an input measures reliance. It cannot prove that changing the input prevents churn. Compare regional recall and the number of cancellations behind it. Review the generated `artifacts/model-card.md` and add your findings.

## 7 · Put the model to work

- **Score one** starts with the customer from the opening question. Change one field. Explain why a model score is not a guarantee.
- **Batch** accepts [three fictional examples](data/new_accounts.csv). Try [a broken file](data/invalid.csv). The error should identify the second data row. Download the scores and match them back by row number. A different contract mix is a possible input shift. Wait 30 days for outcomes before checking performance drift.
- **Fresh process** · `python predict.py data/new_accounts.csv` reloads the pipeline without fitting. Keep `workshop.py` with it. Only load trusted Joblib files you generated. Never accept uploaded model files.
- **Segments** · Compare K = 2 and 3. K-Means sees scaled behavioral clues without churn labels. Describe the groups using their original units. A large silhouette suggests separation, not an outreach strategy.
- **Optional API** · Run `python -m uvicorn churn_api:app --port 8000`. In [FastAPI docs](http://127.0.0.1:8000/docs) try POST /predict. Change tickets to −1 to trigger HTTP 422.

```json
{"tenure_months":4,"monthly_pkr":3600,"contract":"Monthly","autopay":"No","tickets":5,"previous_gb":70,"current_gb":18}
```

## 8 · Make it yours

Pick a real constraint and change [web/app.py](web/app.py). For example, the support team can review only 250 accounts. Add a capacity input in Compare and show which validation settings fit. Explain what happens to recall. Test the boundary where the queue exactly fits and a case where no useful choice fits. A second option is to add a monitoring view that compares missing fees and contract mix with training.

Use [the portfolio template](PORTFOLIO_TEMPLATE.md). Include your own screenshot and a short demo. Run the project from a fresh copy without `artifacts/`. Keep data synthetic. Credit the supplied infrastructure and describe your contribution precisely.
