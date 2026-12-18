import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsRegressor
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tuner import DATA, FEATURES, final_check, load_pool, search


def test_practice_matches_explorer():
    homes = pd.read_csv(DATA / "practice.csv")
    grid = {"n_neighbors": [1, 2, 3], "weights": ["uniform", "distance"]}
    run = GridSearchCV(KNeighborsRegressor(), grid, cv=3, scoring="neg_mean_absolute_error")
    run.fit(homes[["sqft"]], homes.price_m)
    assert [-run.cv_results_[f"split{i}_test_score"][0] for i in range(3)] == pytest.approx([13/3, 4, 2])
    assert run.best_params_ == {"n_neighbors": 3, "weights": "distance"}
    assert -run.best_score_ == pytest.approx(2.768596, abs=.00001)


@pytest.mark.parametrize("folds", [3, 4, 5])
def test_pool_and_refit(folds):
    pool = load_pool()
    experiment, board, baseline, splits = search(pool, [1, 3, 5], ["uniform", "distance"], folds)
    assert len(board) == 6 and len(splits) == folds
    assert all(set(a).isdisjoint(b) for a, b in splits)
    assert sorted(np.concatenate([b for _, b in splits])) == list(range(60))
    assert board.iloc[0]["Mean MAE"] == pytest.approx(-experiment.best_score_)
    assert np.allclose(board.filter(like="Fold ").mean(axis=1), board["Mean MAE"])
    assert baseline > 0
    assert np.allclose(board.loc[board.Neighbours == 1, "Training MAE"], 0)
    scaler = experiment.best_estimator_[0]
    assert scaler.n_samples_seen_ == 60
    assert scaler.mean_ == pytest.approx(pool[FEATURES].mean().values)
    error, report = final_check(experiment)
    assert set(report.home).isdisjoint(pool.home) and len(report) == 12
    assert error == pytest.approx(report.absolute_error.mean())


def test_empty_grid():
    with pytest.raises(ValueError):
        search(load_pool(), [], ["distance"])


def test_app():
    app = AppTest.from_file(str(ROOT / "web/app.py"), default_timeout=30).run()
    assert not app.exception
    assert len(app.dataframe[0].value) == 6
    app.selectbox[0].select(5).run()
    app.multiselect[1].set_value(["uniform"]).run()
    assert len(app.dataframe[0].value) == 3
    assert "Fold 5" in app.dataframe[0].value
    app.button[0].click().run()
    assert not app.exception
    assert app.multiselect[0].disabled and app.selectbox[0].disabled
    assert len(app.dataframe[1].value) == 12


def test_sample_changes_settings_only():
    args = (load_pool(), [1, 3, 5], ["uniform", "distance"])
    grid, all_rows, baseline, folds = search(*args)
    for seed, indices in [(12, [0, 4]), (7, [3, 5])]:
        draw, sample, base, same = search(*args, budget=2, seed=seed)
        assert draw.cv_results_["params"] == [grid.cv_results_["params"][i] for i in indices]
        assert np.allclose(draw.cv_results_["mean_test_score"], grid.cv_results_["mean_test_score"][indices])
        assert base == pytest.approx(baseline)
        assert all(np.array_equal(a[1], b[1]) for a, b in zip(folds, same))
        assert len(sample) == 2
    assert search(*args, budget=6)[0].best_score_ == pytest.approx(grid.best_score_)
    with pytest.raises(ValueError):
        search(*args, budget=7)


def test_sample_controls_lock():
    app = AppTest.from_file(str(ROOT / "web/app.py"), default_timeout=30).run()
    app.toggle[0].set_value(True).run()
    assert len(app.dataframe[0].value) == 2
    app.selectbox[2].select(7).run()
    app.button[0].click().run()
    assert app.toggle[0].disabled and app.selectbox[2].disabled
    assert not app.exception
