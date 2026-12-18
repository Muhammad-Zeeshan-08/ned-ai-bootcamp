# Chapter 02 · Can a line learn from mistakes?

Select **02 · Linear regression** in the [ML Playground](../../../playground/ml/index.html#regression). You already know how to judge a guess. This time we use mistakes to improve the rule itself.

After [setup](../../README.md), start from the repository root.

```bash
cd week3/day1/02_linear_regression
python 01_line_by_hand.py
python 02_gradient_descent.py
```

## One change you can check by hand

Start with **8 × size in thousands + 1**. For home A, 8 × 0.5 + 1 gives 5. The actual price is 6, so the signed error is −1. Try the same calculation on the other homes.

| Home | Size in thousands | Guess | Actual | Guess − actual | Squared miss |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 0.5 | 5 | 6 | −1 | 1 |
| B | 0.8 | 7.4 | 8 | −0.6 | 0.36 |
| C | 1 | 9 | 11 | −2 | 4 |
| D | 1.5 | 13 | 15 | −2 | 4 |

The four squares total 9.36. Divide by 4 to get **2.34**. All guesses are low. Which way should the line move?

First try moving the intercept up by one. Every guess rises by one. Changing the slope by one has a different effect. Home A rises by 0.5 and D by 1.5. This is why the automatic slope adjustment includes size.

<details><summary>Where did the first automatic step come from?</summary>

If an error is e and we increase the guess by a tiny amount h, its square changes from e² to (e + h)². The difference is 2 × e × h + h². Per unit of change, that is 2 × e + h. As the nudge gets tiny, this approaches **2 × e**. This local rate of change tells us which direction reduces the loss.

- Intercept changes all guesses equally. Average twice each error to get −2.8.
- Slope changes each guess according to size. Average twice each error times its size in thousands to get −2.99.
- Use a small fraction of each correction. The new intercept is 1 − 0.2 × (−2.8) = 1.56. The new slope is 8 − 0.2 × (−2.99) = 8.598.

On the Learn screen, click **Reset** and then **1 step**. The MSE falls to about 0.304. A step that is too large can overshoot. Reset before trying a new experiment.
</details>

## Can a perfect practice score fool us?

Open [Compare](../../../playground/ml/index.html#regression-5). Training homes are the practice questions. Validation homes are fresh questions.

| Rule | What happens | What it teaches |
| --- | --- | --- |
| Middle price | Gives every home 9.5 million, regardless of size | **Underfitting** means missing a useful pattern. |
| Memorise | Gets every practice home right by copying the closest known size. Misses both new homes. | **Overfitting** means learning the quirks of the examples so closely that performance suffers on new ones. |
| Fitted line | Misses some practice prices but has the lowest average error on the two fresh homes | **Generalization** means applying a learned pattern to new examples. |

A gap is a clue. With just two validation homes, we need more evidence. Try [tree depth](../../../playground/ml/index.html#trees-6) and later [rotating folds](../../../playground/ml/index.html#tuning-2).

## How much better than a flat guess?

Open [R² in the playground](../../../playground/ml/index.html#regression-6). Each step in size adds 200 sq ft. Keep the central guess at 10 million PKR and change the rise per step. Actual prices are 8, 10 and 12.

| Rise | Guesses | Sum of squared errors | R² |
| ---: | --- | ---: | ---: |
| 0 | 10, 10, 10 | 8 | 0 |
| 1 | 9, 10, 11 | 2 | 0.75 |
| 2 | 8, 10, 12 | 0 | 1 |
| 5 | 5, 10, 15 | 18 | −1.25 |

**Why divide by 8?** The average of the three actual prices is 10. Always guessing 10 costs 2² + 0² + 2² = 8. With rise 1 the line costs 1² + 0² + 1² = 2. The fraction of squared error remaining is 2 ÷ 8 = 0.25. Subtract from 1 to get R² = 0.75. This is a 75% reduction in squared error on these rows. None of this tells us the percentage of predictions that are correct.

The reference uses the mean of the evaluated answers to define a score after observing them. The real baseline learns the **training median** before seeing new answers. They serve different purposes. If all actual values are identical, the reference error is zero and the usual R² formula is undefined.

**Why take a square root?** For rise 1, MAE = (1 + 0 + 1) ÷ 3 ≈ 0.667 million. MSE = 2 ÷ 3 ≈ 0.667 in squared millions. RMSE = √(2 ÷ 3) ≈ 0.816 million. Squaring puts more weight on large misses. Taking the root brings back price units. Try rise 5 to see MAE and RMSE separate.

Open the validation expander in PlotPrice to compare these measures on five homes. For Class 2, run the [companion notebook](../../Module_3_Companion.ipynb) after Chapter 5. It adds a tree and a second line and asks you to explain two errors.

## Mini project · PlotPrice

Build an interactive price estimate and show how much it missed by on fresh homes. The [sample](data/karachi.csv) contains 20 cleaned Week 2 examples. We converted crore to millions by multiplying by 10. Each neighbourhood contributes two training homes, one validation home and one test home. Use only size to predict price. Save the neighbourhood names to investigate mistakes.

### 1. Learn a fresh line

Start `my_app.py` in this folder with a single estimate.

```python
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression

homes = pd.read_csv("data/karachi.csv")
train = homes[homes["split"] == "train"]
line = LinearRegression()
# fit finds the line with the smallest sum of squared misses.
line.fit(train[["sqft"]], train["price_m"])
size = st.slider("Square feet", 950, 4500, 1200, 50)
# predict expects a table with the same column name. Take its first answer.
guess = line.predict(pd.DataFrame({"sqft": [size]}))[0]
st.metric("Million PKR", round(guess, 2))
```

Run `python -m streamlit run my_app.py`. This library solves the straight-line problem directly. It has the same training goal as our repeated steps. We now use individual square feet, so multiply the learned slope `line.coef_[0]` by 100 to explain the change for 100 extra sq ft.

### 2. Make the prediction visible

Draw the ten training homes with size across and price up. Add a line through the predicted prices and a moving point for the slider. Show the training median beside the estimate. Move the slider twice. Only the line’s prediction should move.

### 3. Choose, then test

Reuse Chapter 01’s MAE calculation for both rules on the five validation homes. Pick the smaller MAE. Add a button to check the winner on the five test homes. Sort the absolute misses from largest to smallest and offer a CSV download. Report all prices in millions of PKR.

### 4. Make it yours

Show the two nearest training sizes beside a prediction. Include neighbourhood and actual price. Explain a case where similar sizes have different prices. If you change the model after inspecting test results, reserve fresh examples for the next final check.

### Compare with the reference

```bash
python 03_mini_plotprice.py
python -m pytest -q tests
python -m streamlit run web/app.py
```

Read [plotprice.py](plotprice.py). Include a screenshot, a test for an unsupported size and your largest miss in your project README. Explain why five test examples cannot establish market accuracy.

**Next** · Before a seller shares a price, how likely is a home to fit your budget? Try [Chapter 03 · Logistic regression](../03_logistic_regression/README.md).
