"""Make each fold visible before asking GridSearchCV to repeat the work."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV
from sklearn.neighbors import KNeighborsRegressor

homes = pd.read_csv(Path(__file__).parent / "data/practice.csv")
X = homes[["sqft"]]
y = homes.price_m
# Keep the classroom order so the groups are ABC, DEF, GHI.
folds = KFold(n_splits=3)
errors = []
for train, valid in folds.split(X):
    model = KNeighborsRegressor(n_neighbors=1, algorithm="brute")
    model.fit(X.iloc[train], y.iloc[train])
    guesses = model.predict(X.iloc[valid])
    miss = (y.iloc[valid] - guesses).abs().mean()
    print("Train", "".join(homes.home.iloc[train]), "check", "".join(homes.home.iloc[valid]),
          "MAE", round(miss, 3))
    errors.append(miss)
print("Mean of the three errors:", round(sum(errors) / len(errors), 3))

# Three neighbour counts × two weighting rules × three rounds.
options = {"n_neighbors": [1, 2, 3], "weights": ["uniform", "distance"]}
search = GridSearchCV(KNeighborsRegressor(algorithm="brute"), options, cv=folds,
                      scoring="neg_mean_absolute_error", refit=True)
search.fit(X, y)
for params, score in zip(search.cv_results_["params"], search.cv_results_["mean_test_score"]):
    # scikit-learn maximizes scores. Flip the sign back for an error in PKR millions.
    print(params, "average miss", round(-score, 3))
print("Best in our grid:", search.best_params_)
# The best setting has now been fitted once more on all nine homes.

# Set a budget of two combinations. The folds and scoring stay unchanged.
for seed in [12, 7]:
    sample = RandomizedSearchCV(
        KNeighborsRegressor(algorithm="brute"), options, n_iter=2,
        cv=folds, scoring="neg_mean_absolute_error", random_state=seed,
    )
    sample.fit(X, y)
    print("Seed", seed, "tried", sample.cv_results_["params"])
    print("Lowest sampled MAE", round(-sample.best_score_, 3), "· 6 fold fits + 1 refit")
