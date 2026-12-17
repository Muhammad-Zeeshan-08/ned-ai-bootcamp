from pathlib import Path
import sys

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from budget import chance, load, report, train_model


def test_labels_and_split():
    homes = load()
    assert homes.home.is_unique
    assert homes.split.value_counts().to_dict() == {"train": 28, "test": 8, "validation": 8}
    assert homes.loc[homes.price_m == 20, "within_budget"].eq(1).all()
    assert homes[homes.split == "train"].groupby("sqft").within_budget.sum().tolist() == [4,4,3,2,1,0,0]


def test_predictions_match_lesson():
    homes = load()
    model = train_model(homes)
    sizes = [600, 1100, 1200, 1800]
    guesses = chance(model, sizes)
    assert guesses == pytest.approx([0.9801, 0.6569, 0.5, 0.0199], abs=0.0001)
    homes.loc[homes.split != "train", "within_budget"] = 0
    assert chance(train_model(homes), sizes) == pytest.approx(guesses)
    with pytest.raises(ValueError):
        chance(model, [2000])


def test_threshold_tradeoff():
    homes = load()
    model = train_model(homes)
    for cutoff, alarms, misses in [(0.3, 2, 0), (0.5, 2, 1), (0.8, 0, 2)]:
        rows = report(model, homes, "validation", cutoff)
        assert (rows.result == "False alarm").sum() == alarms
        assert (rows.result == "Miss").sum() == misses
    assert report(model, homes, "test", 0.5).loc[lambda df: df.sqft == 1200, "shortlist"].item() == 1


def test_app():
    app = AppTest.from_file(str(ROOT / "web/app.py"), default_timeout=20).run()
    assert app.metric[1].value == "Call"
    app.slider[1].set_value(80).run()
    assert app.metric[1].value == "Skip"
    app.button[0].click().run()
    assert app.slider[1].disabled
    assert len(app.dataframe) == 3
    assert not app.exception
