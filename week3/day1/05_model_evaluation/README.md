# Chapter 05 · Which mistakes matter?

Open [Model evaluation in the ML Playground](../../../playground/ml/index.html#evaluation). Start with the seven interactive steps before building Model Arena.

**Class imbalance** means some answers are much more common than others. Suppose 95 of 100 customers stay. Always predicting stay earns 95% accuracy while missing all five cancellations. Ask whether missed cancellations or unnecessary calls matter more before choosing recall, precision or a balance such as F1. Compare this with the price errors in the [Class 2 notebook](../../Module_3_Companion.ipynb).

After [Week 3 setup](../../README.md), enter this folder from the repository root.

```bash
cd week3/day1/05_model_evaluation
python 01_accuracy_trap.py
```

## 1. A search tool that misses every affordable home

Only two of twenty homes fit your budget. The other eighteen are too expensive. A tool that skips everything gets 18 ÷ 20 = **90% accuracy**. You go home empty-handed.

Try Call five. You find both affordable homes and call three sellers unnecessarily. The other fifteen homes were correctly skipped. That is (2 + 15) ÷ 20 = **85% accuracy**. Which tool would you keep? Accuracy gives every correct decision the same weight. A large group of easy skips can hide a failure to find affordable homes.

## 2. Follow the same eight homes through four scores

Switch to BudgetCheck’s eight validation homes. The budget is PKR 20 million. **Positive** means the model says Call. **Negative** means Skip. True and false tell us whether that prediction was correct. A price exactly at the budget counts as affordable.

Run `python 02_count_and_score.py`. In the playground choose Original to reproduce the 50% cutoff.

| Actual outcome | Predict Call | Predict Skip |
| --- | --- | --- |
| Fits | 3 good calls (true positives, TP) | 1 missed home (false negative, FN) |
| Over budget | 2 false alarms (false positives, FP) | 2 correct skips (true negatives, TN) |

This is a **confusion matrix**. Every home appears once. Pick V6, an affordable home that the model skipped. Switch it to Call. It moves from FN to TP. Think about what changes before reading the scores. Manually editing decisions is a counting exercise. Keep the original model predictions for a fair evaluation.

Return to Original before checking each calculation below.

| Question | Calculation | Answer |
| --- | --- | --- |
| Accuracy · How often were we right? | (TP + TN) ÷ all = (3 + 2) ÷ 8 | 62.5% |
| Precision · How many calls were worthwhile? | TP ÷ (TP + FP) = 3 ÷ 5 | 60% |
| Recall · How many affordable homes did we find? | TP ÷ (TP + FN) = 3 ÷ 4 | 75% |
| F1 · How well did we balance precision and recall? | 2 × TP ÷ (2 × TP + FP + FN) = 6 ÷ 9 | 66.7% |

**Why does F1 count good calls twice?** Every good call belongs to both groups. Add their sizes, five calls plus four affordable homes. Add the good calls in those groups, three plus three. The resulting 6 ÷ 9 equals the harmonic mean of precision and recall. Try One good call. A precision of 100% and recall of 25% give an ordinary average of 62.5%, but F1 falls to 40%. F1 ignores correct skips, so keep the four counts visible too.

**What happens if we skip every home?** Precision has no calls to judge, so show N/A. Recall and F1 are zero here because four affordable homes exist and we missed all four. If there are no actual positives and no calls, the F1 count formula also has a zero denominator.

## 3. Choose the goal before checking the score

At 30%, BudgetCheck makes six calls and finds all four affordable homes. At 80%, it makes two calls and both fit. Both rules get six of eight decisions right. Prefer recall if missing a home is costly. Prefer precision if each wasted call matters. Use F1 when you want a balance and correct skips are less important. If you have a strict limit of two calls, check the actual number of calls too.

## Mini project · Model Arena

Build an app that compares logistic regression and a decision tree on the **same task**. Refit both models to the same 28 housing examples using floor area alone. LoanLens taught us how trees work. Its financial data have no role in this comparison.

The [fictional dataset](data/homes.csv) reuses Chapter 03’s training and validation homes. Ten new rows marked test replace the old test set because students have already seen those earlier results. Keep them hidden while choosing your model and cutoff.

### Checkpoint A · Make two predictions per home

Create `my_app.py` here. Start with the supplied [training helpers](arena.py) and run `python -m streamlit run my_app.py`.

```python
import streamlit as st
from arena import load, train, features

homes = load()
models = train(homes)
rows = homes[homes.split == "validation"].copy()
cutoff = st.slider("Call at or above (%)", 5, 95, 50, 5) / 100
for name, model in models.items():
    # Column 1 is the probability of Yes for these 0 and 1 labels.
    chance = model.predict_proba(features(rows))[:, 1].round(10)
    rows[name] = (chance >= cutoff).astype(int)
st.dataframe(rows[["home", "fits", *models]])
```

Both classifiers see the same homes in the same order. Rounding removes tiny numerical differences around 50%. The tree uses the share of Yes labels in each leaf. Logistic regression uses its sigmoid. Their probability estimates can differ.

### Checkpoint B · Count first, calculate second

Reuse your counting loop from `02_count_and_score.py`. Turn it into a function that accepts actual and predicted answers. Return the four counts and four scores. Compare with `metrics` in [arena.py](arena.py). In scikit-learn use `confusion_matrix(actual, predicted, labels=[1, 0])` to put Yes first on both axes. Without that argument the library normally puts 0 first.

At 50% the tree should have three good calls, one miss, one false alarm and three correct skips. Its F1 is 75%. Compare with the logistic score of 66.7%. Try 30%. Which model leads now?

### Checkpoint C · Run a fair round

Add a goal selector, a shared cutoff slider and a side-by-side scoreboard. Let the reader inspect each model’s matrix and identify the specific homes behind a mistake. Show ties honestly. Export the comparison with the cutoff and goal.

Choose one model and cutoff using validation. Lock the controls before revealing the ten fresh cases. Display the final scores and export a row for each home with its true label, prediction and outcome. A small classroom sample cannot establish which model will perform best in a real market.

### Checkpoint D · Make it yours

Add a filter that shows only homes on which the two models disagree. Include one example in your GitHub README. Explain your chosen goal, report both validation and final results and include a test for the zero-call case. Once you have seen the test results, reserve new examples for any further independent check.

### Compare with the reference

```bash
python 03_mini_model_arena.py
python -m pytest -q tests
python -m streamlit run web/app.py
```

The command-line example chooses the highest validation F1 among six combinations. The [reference app](web/app.py) lets you select the goal and inspect mistakes before choosing. The [tests](tests/test_arena.py) compare the calculated scores against scikit-learn.

**Next** · Can several trees improve on a single decision tree? Explore [Chapter 06 · Random forest](../06_random_forest/README.md).
