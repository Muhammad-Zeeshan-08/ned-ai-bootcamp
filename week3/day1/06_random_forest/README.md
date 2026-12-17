# Chapter 06 · Can several trees do better than one?

Open the [ML Playground](../../../playground/ml/index.html#forest) and select **06 · Random forest**. Keep the same PKR 20 million budget from BudgetCheck. A Call means the model thinks a home will fit. Skip means it predicts the price will be too high.

After [Week 3 setup](../../README.md), enter this folder from the repository root.

```bash
cd week3/day1/06_random_forest
python 01_one_tree.py
```

## 1. Why a forest?

A tree is easy to follow. But change a few training examples and it may learn a different first question. That can change every branch below it. Try this with a new 1,050 sq ft home.

| Training homes | Last affordable size | First over-budget size | Midpoint | Prediction |
| --- | ---: | ---: | ---: | --- |
| A to F | 1,000 | 1,200 | 1,100 | Call |
| Without C | 800 | 1,200 | 1,000 | Skip |

The home stayed the same. Our evidence changed. Combining trees can reduce this sensitivity when they make different mistakes. If every tree misses the same pattern, adding more trees can repeat the error. One small tree may still be preferable when its performance is similar and you need to explain every decision quickly.

## 2. Where does the randomness come from?

**Different rows.** On Samples, draw six times. Putting a card back each time lets you draw it again. BFAEAB uses B and A twice and leaves out C and D. It still has six entries. This is sampling with replacement, also called bootstrapping. A repeated home counts each time. Try another draw. Sometimes two samples learn the same question.

**Different clues.** On Clues, fix all six rows. Our first tree can only ask about size. The second can only ask about distance. At 1,050 sq ft and 6 km from the centre, they disagree. In a forest we choose a random subset of available features again at each split. The tree still searches for a useful cutoff using the labels. Remember Gini from Chapter 04?

Randomly sampling rows and combining the trees is called **bagging**. A random forest adds random feature selection. Different clues help prevent every tree from leaning on the same strong clue.

## 3. Count votes, then compare shares

Run `python 02_different_trees.py`. A fixed random seed makes the five draws repeatable. The Samples screen lets you make fresh draws. The Votes screen uses the five repeatable examples.

1. Three trees give Call and two give Skip. Majority voting chooses Call.
2. The five tiny trees have pure leaves. Their Yes shares are 100%, 0%, 0%, 100% and 100%. The average is 60%, so both methods agree.
3. On Shares, try 60%, 60% and 0%. Two individual labels say Call. The mean is (60 + 60 + 0) ÷ 3 = **40%**, so averaging gives Skip.
4. Increase the last share to 40%. Its individual label is still Skip, but the mean rises to 53.3%. The group now gives Call.

Scikit-learn’s random forest classifier averages class probabilities. Each tree contributes equally. In this exercise a leaf’s Yes share is the fraction of its training draws that fit. At an exact 50% tie, scikit-learn chooses the first class, 0. BudgetCheck previously used a custom rule that included equality. Keep the same tie rule for both models in this comparison.

## Mini project · HomeVote

Build a Streamlit app that compares one tree with a forest, explains why the trees disagree and checks whether the extra work improved validation F1.

The [112 fictional listings](data/homes.csv) are a fresh sample with three input columns. Size is in square feet, distance to the centre is in kilometres and age is in years. Price in millions creates the answer. Price, ID and split stay out of the features. We have 72 training, 20 validation and 20 test homes. The six examples above are a separate teaching exercise.

### Checkpoint A · Train two models

Create `my_app.py` in this chapter. Run `python -m streamlit run my_app.py`.

```python
import streamlit as st
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from homevote import FEATURES, load

homes = load()
rows = homes[homes.split == "train"]
X = rows[FEATURES]
y = rows.fits
count = st.select_slider("Trees", options=[3, 5, 9, 15], value=5)

# Allow up to three questions along each path in both models.
single = DecisionTreeClassifier(max_depth=3, random_state=42)
forest = RandomForestClassifier(
    n_estimators=count,  # number of trees
    bootstrap=True,      # sample training rows with replacement
    max_features=1,      # try one randomly selected clue per split
    max_depth=3,
    random_state=42,     # repeat the experiment when sliders change
)
single.fit(X, y)
forest.fit(X, y)
st.write("Trees trained", len(forest.estimators_))
```

### Checkpoint B · Inspect one prediction

Create sliders for the three clues. Start with 1,050 sq ft, 6 km and 10 years. Use the same row for both models.

```python
import pandas as pd

home = pd.DataFrame([[1050, 6, 10]], columns=FEATURES)
shares = []
for tree in forest.estimators_:
    # First row, second column. The second class is Yes.
    share = tree.predict_proba(home.to_numpy())[0, 1]
    shares.append(share)
st.write("Each tree", shares)
st.write("Our average", sum(shares) / len(shares))
st.write("Library result", forest.predict_proba(home)[0, 1])
```

The two averages should agree. With five trees the estimate is about 44.7%. Inspect the first tree’s sample using `forest.estimators_samples_[0]`. These are positions in the training table. Use `rows.iloc[positions]` to keep repeated draws. Trace a path as you did in LoanLens and count the Yes draws at the final leaf.

### Checkpoint C · Compare on validation

Use Chapter 05’s precision, recall, accuracy and F1 calculations. Compare the same 20 validation homes. Keep the seed, maximum depth and features fixed while changing the forest size. The single tree uses every training home once and can consider all three clues at each split.

| Model | Validation F1 |
| --- | ---: |
| Single tree | 74.1% |
| 3 trees | 47.6% |
| 5 trees | 80.0% |
| 9 trees | 78.3% |
| 15 trees | 76.9% |

The five-tree forest leads in this particular run. This sample is small. A different seed or different listings could change the order. Adding trees can stabilize an average without improving every score along the way.

### Checkpoint D · Choose and explain

Lock the chosen model and forest size before revealing the last 20 homes. Export the final predictions and explain a false alarm or miss in your README. These fictional prices cannot establish actual market performance.

**Make it yours.** Add a disagreement view. Find a listing where the single tree and forest make different calls. Show the tree shares, the average and a screenshot. Test that changing the example sliders leaves validation scores unchanged.

### Compare with the worked version

```bash
python 03_mini_homevote.py
python -m pytest -q tests
python -m streamlit run web/app.py
```

The [training helpers](homevote.py) and [reference app](web/app.py) keep fitting separate from display. The [data generator](make_data.py) documents how the examples were invented. The last two browser steps use actual fitted trees exported by [export_playground.py](export_playground.py). If you change the classroom data or training settings, rerun that script to refresh the offline models. It exports the tree structures and validation rows only.

**Next** · What if the file contains construction years instead of building ages? Try [Chapter 07 · Feature engineering and scaling](../../day2/07_feature_engineering/README.md).
