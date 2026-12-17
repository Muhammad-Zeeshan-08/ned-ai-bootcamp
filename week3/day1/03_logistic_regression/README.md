# Chapter 03 · Should we call the seller?

Open the [ML Playground](../../../playground/ml/index.html#logistic) and select **03 · Logistic regression**. You have a budget of PKR 20 million, or 2 crore. A seller has shared the floor area but left the price blank. Which homes are worth a call?

## Why learn another model?

Imagine two homes of 1,200 sq ft. One costs 17 million and the other costs 22 million. PlotPrice uses only size, so it gives both homes the same price estimate. Checking that estimate against your budget gives a decision. It leaves the uncertainty unexplained.

1. **If we know the price**, compare it with 20. No learning needed.
2. **If we want a price estimate**, use Chapter 02’s linear regression. Its answer is in millions of PKR.
3. **If we want the chance of fitting the budget**, learn from past Yes and No answers. Logistic regression estimates the probability of Yes. A separate rule decides when to call.

Try fitting a straight line to the 0 and 1 answers. In our sample, it gives 108.9% at 600 sq ft and −8.9% at 1,800. Neither is a possible probability. Logistic regression uses an S-shaped conversion called the sigmoid to keep its estimates in range. A valid range alone cannot guarantee accurate probabilities.

## Follow one listing all the way through

After [setup](../../README.md), run these commands from the repository root.

```bash
cd week3/day1/03_logistic_regression
python 01_prices_to_labels.py
python 02_line_vs_curve.py
```

- **Labels.** Four past 1,200 sq ft homes cost 17, 20, 22 and 24 million. The answers are 1, 1, 0, 0. Two out of four fit. A price exactly at the budget qualifies.
- **Input.** A new 1,100 sq ft home is half a 200 sq ft step below 1,200. Its input is (1,100 − 1,200) ÷ 200 = −0.5.
- **Score.** Remember slope × input + intercept? Training gives a slope near −1.299 and an intercept near zero. Multiply −1.299 by −0.5 to get about 0.65.
- **Probability.** The sigmoid converts 0.65 to about 0.657. In Python, `predict_proba` returns two numbers. In this example the first is the chance of No and the second is the chance of Yes. Together they add to 1.
- **Decision.** At a 50% threshold, 65.7% is high enough to call. At 80%, skip it. Which part changed?

The Fit screen starts at 50% for every home. Try one step before finishing training. It uses gradient descent to demonstrate how the slope changes. Scikit-learn uses its own optimizer to fit the model. Both use the same 28 training homes.

## Mini project · BudgetCheck

Build a tool for a house hunter who wants to plan calls. Use [homes.csv](data/homes.csv), a separate fictional sample of 44 homes. Each row has a unique home ID, area in square feet, historical asking price in millions of PKR and a split. There are 28 training, 8 validation and 8 test rows. The price creates the answer. Putting price in the model inputs would leak that answer.

### 1. Get one prediction working

Create `my_app.py` here. Start with this small version and run `python -m streamlit run my_app.py`.

```python
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression

homes = pd.read_csv("data/homes.csv")
train = homes[homes["split"] == "train"]
# Convert sizes into steps. Double brackets keep a table with one column.
X = (train[["sqft"]] - 1200) / 200
y = (train["price_m"] <= 20).astype(int)
model = LogisticRegression().fit(X, y)

size = st.slider("Square feet", 600, 1800, 1100, 50)
# Transform a new size in exactly the same way as the training sizes.
new_home = pd.DataFrame({"sqft": [(size - 1200) / 200]})
p = model.predict_proba(new_home)[0, 1]  # First home, Yes column
st.metric("Chance of fitting the budget", f"{p:.1%}")
```

You should see **65.7%** at 1,100 sq ft. Add a second slider for the threshold from 10 to 90. Divide the selected percentage by 100 before comparing it with `p`. Display Call when the chance meets or exceeds that cutoff. Keep the budget fixed. Changing the budget would change the training labels and require fitting again.

### 2. Check every validation decision

Predict the eight validation probabilities using the same size conversion. Compare each decision with the recorded label. A call for an over-budget home is a **false alarm** (false positive). Skipping an affordable home is a **miss** (false negative). Display a table and count each kind of mistake.

| Cutoff | Calls | False alarms | Misses | Correct |
| --- | ---: | ---: | ---: | ---: |
| 30% | 6 | 2 | 0 | 6 of 8 |
| 50% | 5 | 2 | 1 | 5 of 8 |
| 80% | 2 | 0 | 2 | 6 of 8 |

**Same accuracy, different experience.** Which rule would you choose if you only had time for two calls? What if you had all afternoon and wanted to avoid missing a single affordable home?

### 3. Lock your choice and test it

Choose your cutoff using validation examples. Add a button that locks that choice for the session and reveals results on the eight test homes. Include a CSV download with estimates, decisions, cutoff and actual outcomes. Explain one surprising mistake. The sample is tiny and omits location and condition, so avoid claims about real market accuracy.

### 4. Make it yours

Add a call limit. Sort listings by probability and show the highest-ranked homes up to that limit. Test what happens when fewer homes clear the cutoff than the available slots. Include a screenshot, your threshold rationale and that test in your GitHub README.

### Check the worked version

```bash
python 03_mini_budgetcheck.py
python -m pytest -q tests
python -m streamlit run web/app.py
```

The [model functions](budget.py) keep the arithmetic separate from the [interface](web/app.py). The command-line example chooses 30% because it prioritizes fewer misses on validation. You can choose a different strategy in the app.

**Next** · Can one straight cutoff capture a two-question checklist? Explore [Chapter 04 · Decision trees](../04_decision_trees/README.md).
