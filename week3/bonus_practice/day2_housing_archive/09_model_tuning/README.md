# Chapter 09 · Did we get lucky with our split?

Try [Model tuning in the ML Playground](../../../playground/ml/index.html#tuning). Complete the seven screens before building Model Tuner. After [Week 3 setup](../../README.md), enter the folder from the repository root.

```bash
cd week3/day2/09_model_tuning
python 01_one_split.py
```

## In class · Follow one home through three rounds

Predict a home’s price by copying the training home closest in size. Use [nine fictional homes](data/practice.csv). Each letter stands for one home. All prices and misses are millions of PKR.

When checking ABC, home B has 980 square feet. Its closest training home is E at 1,060 square feet. E costs 20 million, so our guess for B is 20. B actually costs 10. That one error contributes 10 million to the total.

| Round | Train on | Check on | Absolute misses | Mean absolute error |
| --- | --- | --- | --- | ---: |
| 1 | DEF GHI | ABC | 1, 10, 2 | 4.333 |
| 2 | ABC GHI | DEF | 1, 10, 1 | 4.000 |
| 3 | ABC DEF | GHI | 1, 2, 3 | 2.000 |

If we saw only round 3, we might expect errors of 2 million. A different split makes the same rule look much worse. Both the available training examples and the difficulty of the validation examples change.

**K-Fold cross-validation** divides the development rows into K groups. Take turns holding out one group, train a fresh model on the rest and measure its error on the held-out group. Here each home trains twice and gets checked once. The mean across rounds is about **3.444 million**. Keep the individual scores alongside the average.

A single holdout can be useful with ample representative data. Cross-validation helps check sensitivity to the split when data are limited. For time-ordered examples, validate on later dates. Keep repeated observations from one property together if you need to predict new properties.

## Change one setting

Run `python 02_kfold_grid.py`. A **hyperparameter** is a choice made before fitting. A tree learns its cutoffs, but we can choose its maximum depth. For a neighbour model we set the number of neighbours and how much each one counts.

- **One neighbour.** B copies E’s 20. The miss is 10.
- **Two uniform neighbours.** E costs 20 and G costs 8. Their average is 14. The miss is 4.
- **Distance weighting.** Closer neighbours get more weight. E is 80 square feet away and G is 165 away. The weights are proportional to 1/80 and 1/165. Scikit-learn handles exact matches separately.

K in K-Fold counts groups of rows. The neighbour count tells the price rule how many homes to consult. These choices are independent. K in Chapter 08 counted clusters.

## Let GridSearchCV do the repetition

Three neighbour counts (1, 2, 3) × two weighting rules (uniform and distance) give six candidates. Test each on the same three folds for 18 fits. Scikit-learn maximizes its score, so we request negative MAE. A score of −2 beats −4. Negate the score again to show positive error.

Round 1 alone favours two uniform neighbours. Across all three rounds, three distance-weighted neighbours have the lowest mean error, about 2.769. Two uniform neighbours score about 2.778. The difference is tiny compared with the variation across rounds. The best score in a short list is not proof of a universally better rule.

**Checkpoint.** Explain why all nine rows have influenced our choice. These nine cannot now give us an independent final check.

## How much can we learn in six fits?

Try [Sample](../../../playground/ml/index.html#tuning-6). Imagine each training run takes a minute. GridSearchCV tries all six pairs on three folds, or 18 minutes. RandomizedSearchCV with `n_iter=2` draws two pairs, or six minutes. Each method spends one more fit training its winner on the full development pool. Real fit durations vary.

| Practice search | Draws | Fold fits | Best validation MAE in millions |
| --- | ---: | ---: | ---: |
| Grid | 6 | 18 | 2.769 |
| Sample, seed 12 | 2 | 6 | 2.778 |
| Sample, seed 7 | 2 | 6 | 2.769 |

Run `python 02_kfold_grid.py` to reproduce the draws. Both use the same nine practice homes. For lists of options, the sampler draws distinct pairs without replacement. With a distribution it can draw with replacement. The seed makes the draw repeatable in the same environment. Decide your trial budget first. Trying many seeds and keeping only the luckiest one hides how much work you did.

In the Model Tuner app, enable **Try a random sample of settings**. Compare two combinations with the full grid on the larger development pool. The app uses different homes and counts, so the scores will differ from the practice table. Record one hypothesis, the search type, seed, budget, folds and outcome. Freeze the decision before the final test.

## Practice project · Model Tuner

Build a comparison dashboard using [60 development homes](data/development.csv). Keep the separate 12 test homes outside every fold. This new fictional sample includes size, distance to the centre and building age. The answer is asking price in millions of PKR.

### 1. Run one small search

Create `my_app.py` in this folder. Run `python -m streamlit run my_app.py`.

```python
import streamlit as st
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tuner import FEATURES, TARGET, load_pool

homes = load_pool()
# Fit the scaler separately on the training rows of every round.
model = make_pipeline(StandardScaler(), KNeighborsRegressor())
# The double underscore sends a setting to the neighbour step.
options = {
    "kneighborsregressor__n_neighbors": [1, 3, 5],
    "kneighborsregressor__weights": ["uniform", "distance"],
}
folds = KFold(n_splits=3, shuffle=True, random_state=42)
search = GridSearchCV(model, options, cv=folds,
                      scoring="neg_mean_absolute_error",
                      return_train_score=True, refit=True)
search.fit(homes[FEATURES], homes[TARGET])
st.write(search.best_params_)
st.metric("Mean validation MAE", round(-search.best_score_, 3))
```

The practice rows used a fixed order so we could follow the letters. Here we shuffle independent homes with a fixed seed to repeat the same folds. Using the full pool to set the scaling statistics before creating folds would leak validation information.

### 2. Inspect the mistakes

Add choices for 3, 4 or 5 folds and both hyperparameters. Show the number of fits before training. Include a median-price baseline, training error, each validation error, mean and spread. Use the same folds for every comparison. Spread here means the standard deviation of the fold errors.

- **Underfitting** can show up as large errors on both practice and held-out examples. One fixed price ignores all three inputs.
- **Overfitting** can show up when a model fits practice examples extremely well but performs worse on fresh ones than a simpler alternative. With one neighbour a training home can find itself. Compare its uniform-weight validation error with three neighbours. A training gap alone cannot diagnose overfitting.

### 3. Refit and check once

The default project has three neighbour counts (1, 3, 5), two weighting rules and three folds. That is 18 candidate fits. The baseline takes three separate fits. With refit enabled, the winning pipeline trains once more on all 60 rows. Its default validation MAE should be about 1.778 million versus about 4.118 for the median baseline.

Lock your selection before loading the 12 test answers. Report test MAE and inspect the largest miss. Export the grid results and final predictions. Changing settings after seeing the test result requires a fresh independent check.

**Make it yours.** Add a chart showing each candidate’s training and validation errors together. Explain one case where a lower practice error failed to improve validation. Include your search options, seed and a screenshot in your portfolio.

### Check the reference

```bash
python 03_mini_model_tuner.py
python -m pytest -q tests
python -m streamlit run web/app.py
```

See the [training functions](tuner.py), [reference app](web/app.py) and [tests](tests/test_tuner.py).

**Next** · How can we ensure every new listing goes through the same preparation steps? Explore [Chapter 10 · Pipeline Studio](../10_pipelines/README.md).
