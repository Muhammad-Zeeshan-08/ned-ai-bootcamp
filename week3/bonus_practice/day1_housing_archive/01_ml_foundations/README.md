# Chapter 01 · Can we trust a price prediction?

Open [ML Playground](../../../playground/ml/index.html#foundations) and select **01 · ML foundations**. Complete the seven steps. Then follow [Week 3 setup](../../README.md) and enter this folder from the repository root.

```bash
cd week3/day1/01_ml_foundations
python 01_find_the_pattern.py
python 02_features_and_target.py
```

In the first script, change the price of the 500 sq ft home from 5 to 6. Does the rate learned from all four homes still predict exactly 12 for the new home? In the second script, point to the two inputs in the first row. Which value would be missing if the owner had just called?

## Which part is AI?

In the [AI map](../../../playground/ml/index.html#foundations), select the method for each job on a property website. The nested boxes show how the terms fit together.

| Job | Where does the behaviour come from? | Most specific description here |
| --- | --- | --- |
| Suggest repairs from symptoms | Experts write rules for a system to reason with | Rule-based artificial intelligence |
| Estimate a price from size | A line learns a rate from previous sales | Machine learning |
| Recognise a kitchen photo | Many neural network layers learn to combine simpler patterns | Deep learning |

Deep learning is a kind of machine learning, which sits inside AI. A rule like “if the required field is blank, show an error” also illustrates when plain software is sufficient. Use known rules directly when they already decide the task.

In scikit-learn an **estimator** is an object that can learn using `fit`. A **transformer** can learn a preparation rule, then apply it with `transform`. A **predictor** can use `predict` to produce an answer. A **pipeline** lets us run preparation and prediction in order. In [Chapter 10](../../day2/10_pipelines/README.md) you will build one.

**Class 1 record** · Write five lines about the eight homes. Name the person who needs the estimate, one row and its target, the four training and two validation and two test IDs, the validation MAE of the median rule and one clue you would reject. For a yes/no target count each answer before splitting. In [ChurnGuard](../../day2/13_churnguard_starter/README.md) run `python explore.py` and explain why the more frequent answer is a useful starting comparison.

## Mini project · Leakage Detective

A coworker claims their rule never misses. Build a small app to show whether a seller could actually use it before setting a price. Start with [practice_homes.csv](data/practice_homes.csv). Each row is a home. The split column tells you what job the row has.

### 1. Make one honest guess

Create `my_app.py` in this folder. Run it with `python -m streamlit run my_app.py`.

```python
import pandas as pd
import streamlit as st

homes = pd.read_csv("data/practice_homes.csv")
train = homes[homes["split"] == "train"]
check = homes[homes["split"] == "validation"].copy()
# Give both new homes the middle price from training.
check["guess"] = train["price_m"].median()
st.dataframe(check)
```

E and F should both get 9.5. Subtract the real price, take `.abs()` to remove the sign, then take `.mean()` to average. Your first MAE should be (3.5 + 4.5) ÷ 2 = **4 million**.

### 2. Try a rule that uses size

Divide each training price by its floor area. Home A gives 6 million ÷ 500 = 0.012 million per sq ft. Average the four rates, then multiply the result by each validation size. E should get **12.9 million**. Display both MAEs side by side.

### 3. Catch the shortcut

Use `st.multiselect` to offer floor area, bedrooms, price per sq ft and a fee calculated as 2% of asking price. For each selected field, show whether it exists before pricing. Explain why. Keep the audit separate from the two fixed rules.

Add a toggle to show the fake rule. Divide E’s own price by its size and multiply back. The error is zero, yet a new seller cannot supply the first number. Exclude this shortcut from the competition.

### 4. Finish the audit

Choose the lower validation MAE from the two usable rules. Add a button to evaluate only that winner on G and H. Export the validation evidence as CSV. Add a new clue of your own and explain how you verified when it becomes available.

### Compare with the reference

```bash
python 03_mini_leakage_detective.py
python -m pytest -q tests
python -m streamlit run web/app.py
```

See [detective.py](detective.py) for the calculations. In your GitHub README, show one rejected clue and one accepted clue. Include a test that changes the hidden prices without changing your guesses.

**Next** · We forced the size rule through zero. [Chapter 02](../02_linear_regression/README.md) lets the whole line move.
