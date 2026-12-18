from pathlib import Path
import sys
import runpy
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from plotprice import DATA, estimate, learn, report


def test_first_step():
    step = runpy.run_path(str(ROOT / "02_gradient_descent.py"))["step"]
    assert step(8, 1) == pytest.approx((8.598, 1.56))


def test_selection_before_test():
    homes = pd.read_csv(DATA)
    assert homes.listing_id.is_unique
    assert homes.split.value_counts().to_dict() == {"train":10,"validation":5,"test":5}
    models, scores, winner = learn(homes)
    assert scores[winner] == min(scores.values())
    assert winner == "Size line"
    assert scores["Middle price"] == pytest.approx(8.0)
    rows = report(models[winner], homes[homes.split == "test"])
    assert len(rows) == 5 and rows.absolute_error.is_monotonic_decreasing
    assert round(rows["absolute_error"].mean(), 2) == 5.67
    homes.loc[homes.split == "test", "price_m"] = 999
    assert learn(homes)[1:] == (scores, winner)


def test_estimate():
    homes = pd.read_csv(DATA)
    models, _, _ = learn(homes)
    model = models["Size line"]
    assert estimate(model, homes, 1200) < estimate(model, homes, 1800)
    with pytest.raises(ValueError):
        estimate(model, homes, 0)


def test_demo():
    app = AppTest.from_file(str(ROOT / "web/app.py"), default_timeout=20).run()
    first = app.metric[1].value
    app.slider[0].set_value(1800).run()
    assert app.metric[1].value != first
    app.button[0].click().run()
    assert len(app.dataframe[0].value) == 5 and not app.exception


@pytest.mark.parametrize("rise, expected", [(0, 0), (1, .75), (2, 1), (5, -1.25)])
def test_playground_scores(rise, expected):
    from plotprice import metrics
    rows = pd.DataFrame({"price_m": [8, 10, 12], "prediction": [10-rise, 10, 10+rise]})
    rows["absolute_error"] = (rows.prediction - rows.price_m).abs()
    scores = metrics(rows)
    assert scores["R²"] == pytest.approx(expected)
    assert scores["RMSE"] ** 2 == pytest.approx(scores["MSE"])
    assert metrics(rows.assign(price_m=10, prediction=10, absolute_error=0))["R²"] is None
