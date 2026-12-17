# Chapter 04 · How does a tree choose its questions?

Open the [ML Playground](../../../playground/ml/index.html#trees) and select **04 · Decision trees**. Start with your own checklist. Then hide the checklist and see whether a computer can discover it from examples.

## 1. Follow your own rule

You want a flat costing at most PKR 60,000 per month with a commute of at most 40 minutes. Follow the highlighted path for these cases.

| Rent | Commute | Ask about rent first | Ask about commute first |
| --- | --- | --- | --- |
| 50k | 30 min | Shortlist after two questions | Shortlist after two questions |
| 70k | 10 min | Skip after one | Skip after two |
| 30k | 50 min | Skip after two | Skip after one |

The top question is the **root**. Each answer takes a **branch**. A final answer is a **leaf**. The order can change the work even when the decisions agree.

After [setup](../../README.md), start from the repository root.

```bash
cd week3/day1/04_decision_trees
python 01_rental_tree.py
```

Try changing one limit in the script. Predict which rows will change before running it again.

## 2. Why learn another classifier?

In Chapter 03 you converted a probability into a decision. With two unmodified inputs, ordinary logistic regression at a fixed threshold draws a straight boundary. Our rental checklist has a corner. On the Boundary screen, look at 30k and 50 minutes, 50k and 30 minutes, then 70k and 10 minutes. All three have the same toy sum of 80. Only the middle flat qualifies.

That middle point lies halfway between the other two. Any straight line with both ends strictly on the Skip side also leaves the middle on that side. A tree can ask about rent and commute separately. This makes it useful when a rule depends on several cutoffs. Which model works better on a new task is a question for validation.

## 3. Turn colours into arithmetic

On Split, compare two possible rent limits. On Gini, put four green and two orange balls in the group. Draw twice, replacing the first ball. The chance of different colours is called Gini impurity.

- Green then orange gives 4/6 × 2/6 = 8/36.
- Orange then green gives 2/6 × 4/6 = 8/36.
- Together that is 16/36, or about 0.444.

On Grow, the 60k split sends six flats to that mixed group and three to a group with only Skips. Weight each group by how many flats it contains. The combined score is (6/9 × 0.444) + (3/9 × 0) ≈ **0.296**. Lower means the groups agree more.

```bash
python 02_learn_the_questions.py
```

The program tries cutoffs between neighbouring values. Halfway between 50k and 70k is 60k. The rent and commute questions tie here. Scikit-learn may ask about commute first. Check the predictions before deciding whether a different order is a problem.

## Mini project · LoanLens

Build an interactive explanation of a fictional tree. The [36 invented cases](data/fictional_cases.csv) contain monthly income and monthly debt payments in thousands of PKR. The recorded label is 1 for a simulated historical Yes and 0 for No. There are 20 training, eight validation and eight test cases. Keep the ID and split out of the inputs.

The question is whether the tree can reproduce past labels. The data contain no repayment outcomes. A clear explanation of a prediction cannot establish that a historical decision was fair. Use fictional examples only. This project is unsuitable for real lending decisions.

### Checkpoint A · Train your first tree

Create `my_app.py` in this folder and run `python -m streamlit run my_app.py`.

```python
import pandas as pd
import streamlit as st
from sklearn.tree import DecisionTreeClassifier, export_text

cases = pd.read_csv("data/fictional_cases.csv")
training = cases[cases["split"] == "train"]
features = ["income_k", "debt_k"]
# Depth limits the number of questions along a single path.
depth = st.slider("Maximum questions", 1, 4, 2)
tree = DecisionTreeClassifier(max_depth=depth, random_state=42)
tree.fit(training[features], training["recorded_yes"])
# Read the rules before drawing them.
st.code(export_text(tree, feature_names=features))
```

### Checkpoint B · Measure how well it travels

Use `tree.score(inputs, labels)` to get the fraction of correct predictions. Compare training and validation separately. Make a guess before moving the slider.

| Maximum depth | Training correct | Validation correct |
| --- | ---: | ---: |
| 1 | 16/20 | 5/8 |
| 2 | 18/20 | 8/8 |
| 3 | 19/20 | 7/8 |
| 4 | 20/20 | 5/8 |

The deeper tree learned exceptions that hurt its performance on fresh examples. Choose a depth using validation. Eight correct answers on eight examples still leave substantial uncertainty.

### Checkpoint C · Explain one path

Add sliders for income and payments. Start at 90k and 20k with depth two. Follow the printed rules by hand before calling `tree.predict`. The first question asks whether payments are at most 25k. The second asks whether income is at most 70k. The answers are Yes then No. The final predicted label is Yes.

Compare that with payments of 30k. Why might the second question now use 110k? Inspect the training cases in each leaf. One leaf contains eight No labels. The other contains a tie and this classifier selects class 0 in a tie. The groups have different mixes despite sharing a predicted label.

Use [trace and diagram](loanlens.py) as a reference for highlighting each comparison. Try one value exactly on a cutoff and another just above it.

### Checkpoint D · Test and publish your work

Lock the chosen depth before opening the test cases. Download a CSV containing the case IDs, predicted and recorded labels, depth and whether the prediction matched. Explain one mismatch in your README. Include screenshots of two paths and a discussion of a possible source of bias in historical decisions.

**Make it yours.** Add a side-by-side comparison for two fictional cases. Highlight the first question where their paths diverge. Write a test for cases that share the same path.

### Check the worked example

```bash
python 03_mini_loanlens.py
python -m pytest -q tests
python -m streamlit run web/app.py
```

The [reference app](web/app.py) uses the fitted tree to draw its branches and find the training examples at each leaf. The [tests](tests/test_loanlens.py) verify that the traced paths reach the same leaves as scikit-learn.

**Next** · What can a high accuracy score hide? Investigate [Chapter 05 · Model evaluation](../05_model_evaluation/README.md).
