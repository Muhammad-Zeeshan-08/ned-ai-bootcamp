# ChurnGuard · Instructor reference

A complete offline telecom churn demonstration using 10,000 fictional accounts. It runs independently from the starter. Keep this solution separate until students have defended their own validation choices.

![ChurnGuard validation dashboard](dashboard.png)

## Run from this folder

Use Python 3.12 in an activated environment. The Week 3 environment already contains these packages.

```bash
python -m pip install -r requirements.txt
python explore.py
python train.py --final
python -m pytest -q tests checkpoints.py
python predict.py
python -m streamlit run web/app.py
```

For practice use `python train.py` without the final flag. This keeps the test set closed in the dashboard. Stop Streamlit before changing the workshop. Always regenerate trusted artifacts after a change. The model uses a Python function defined in workshop.py. Keep the matching code and environment. The [model card](MODEL_CARD.md) records the reference run. Only synthetic data is provided. See the [data dictionary](data/README.md).

## How the chapters connect

| Chapter | Live checkpoint |
| --- | --- |
| 01 · Foundations | Run explore.py. Ask when closure_reason becomes available. Show stratified IDs and the majority rule. |
| 02 · Linear regression | Point out 97 out-of-range validation scores in the reference straight-line experiment. |
| 03 · Logistic regression | Compare probabilities at 30% and 50%. Explain that a threshold controls an action. |
| 04 · Trees | Show how max_depth limits the number of questions on a path. |
| 05 · Evaluation | Trace the four confusion cells. Ask who pays for each error. |
| 06 · Forests | Compare a single tree with a forest of 60 trees averaging class probabilities. |
| 07 · Feature engineering | Contrast a 52 GB drop and a 10 GB increase. Explain median fee replacement. |
| 08 · K-Means | Open Segments. Compare two K values. No target is used. |
| 09 · Tuning | Show the split before the grid. Only training folds pick depth. |
| 10 · Pipelines | Trace engineered input → numeric and categorical branches → classifier. |
| 11 · Inference | Run predict.py in another process and compare with Batch. Send a bad request through FastAPI. |
| 12 · Responsible use | Explain shuffle importance, regional sample sizes, delayed outcomes and model limitations. |

## Walkthrough and answer key

The 6,000 training rows contain 1,467 cancellations. Guessing stay has 75.55% accuracy but no true positives. The 2,000 validation accounts and 2,000 test accounts each contain 489 cancellations. The reference chooses maximum validation F1, then higher precision and a smaller queue. Three folds search depth at the classifier default. The threshold sweep uses the separate validation set. No fitting happens on either evaluation set.

| Validation at 30% | Reviews | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Majority | 0 | 0 | 0 | 0 |
| Logistic | 632 | .481 | .622 | .542 |
| Tree | 707 | .444 | .642 | .525 |
| Forest | 657 | .476 | .640 | .546 |

The forest wins this rule narrowly. Logistic regression is a defensible simpler choice if agreed in advance. Moving the forest cutoff to 50% shrinks the queue from 657 to 210 and catches 143 instead of 313 churners. If capacity is 250, ask students to search all eligible validation rows. Threshold selection must precede opening test results.

**Held-out check** · At 30% the depth-10 forest flags 675 of 2,000. It catches 311, misses 178, raises 364 false alarms and correctly leaves 1,147 alone. Precision is .461, recall .636 and F1 .534. Accuracy is .729. The majority rule has higher accuracy while identifying nobody. These results are specific to the fictional generator and software versions.

**Two mistakes to discuss**

- A 42-month annual subscriber with one ticket and rising use scored about 1.8% but left. An unobserved factor could matter. We cannot know the reason.
- A 35-month monthly subscriber with three tickets and a 27 GB usage drop scored about 75.7% but stayed. A usage drop can be temporary. A score does not establish intent.

Regional recall ranges from .589 in North (90 churners) to .653 in South (170 churners). Ask students what evidence would be needed before interpreting that gap. The region is synthetic. Avoid claims of representativeness.

## Optional API demo

Run `python -m uvicorn churn_api:app --port 8000`. Open [interactive docs](http://127.0.0.1:8000/docs) and send the first row of data/new_accounts.csv to POST /predict. The score is approximately .878. The second row scores .034 and the missing-fee example scores .148. Change tickets to −1 and expect 422. The Streamlit dashboard and API use the same service module and can run independently.
