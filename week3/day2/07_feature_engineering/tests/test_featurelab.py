from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from featurelab import DATA, METHODS, compare, derive, prepare

AGE = ("listed_year", "Difference", "built_year")


def test_two_rulers():
    data = pd.DataFrame({"age": [10, 10, 30, 30], "constant": [1] * 4})
    new = pd.DataFrame({"age": [25, 40], "constant": [1, 1]})
    for method, expected in [("Min-Max", [.75, 1.5]), ("Standardization", [.5, 2])]:
        recipe = prepare(data, method).fit(data)
        assert recipe.transform(new)[:, 0] == pytest.approx(expected)
        assert recipe.transform(new)[:, 1].tolist() == [0, 0]


def test_category_and_gaps():
    train = pd.DataFrame({"size": [100, 200, np.nan, 300], "area": ["C", "C", "G", np.nan]})
    recipe = prepare(train, "Original units").fit(train)
    assert recipe.transform(train)[2, 0] == 200
    assert recipe.transform(train)[3].tolist() == [300, 1, 0]
    assert recipe.transform(pd.DataFrame({"size": [120], "area": ["Unknown"]}))[0].tolist() == [120, 0, 0]


@pytest.mark.parametrize("method", METHODS)
def test_validation_never_sets_the_scale(method):
    data = pd.read_csv(DATA)
    inputs = list(data)[:-1]
    args = ("price_m", inputs, method)
    scores, guesses, output, _ = compare(data, *args, derived=AGE)
    assert output.split.value_counts().to_dict() == {"train": 27, "validation": 9}
    assert output.isna().sum().sum() == 0
    assert "num__price_m" not in output
    train = output.split == "train"
    data.loc[~train, ["sqft", "area"]] = [100000, "New area"]
    _, _, changed, _ = compare(data, *args, derived=AGE)
    pd.testing.assert_frame_equal(output[train], changed[train])
    assert (changed.filter(like="cat__area_")[~train] == 0).all().all()
    assert scores["Original inputs"] == pytest.approx((guesses.actual - guesses["Original inputs"]).abs().mean())


def test_custom_data_and_errors():
    data = pd.DataFrame({"a": range(12), "b": range(12), "y": range(12)})
    assert pd.isna(derive(data, "a", "Ratio", "b").iloc[0])
    _, _, result, _ = compare(data, "y", ["a", "b"], "Min-Max", "mean", ("a", "Ratio", "b"), True)
    assert list(result) == ["split", "num__derived_value", "target"]
    assert result.num__derived_value.eq(0).all()
    with pytest.raises(ValueError, match="target separate"):
        compare(data, "y", ["a", "y"], "Min-Max")
    with pytest.raises(ValueError, match="at least eight"):
        compare(data.head(), "y", ["a"], "Min-Max")


def test_app():
    app = AppTest.from_file(str(ROOT / "web/app.py"), default_timeout=30).run()
    assert not app.exception
    assert len(app.metric) == 3
    app.checkbox[0].check().run()
    assert "num__built_year" not in app.dataframe[-1].value
    app.radio[1].set_value("Standardization").run()
    assert not app.exception
    app.toggle[0].set_value(False).run()
    assert len(app.metric) == 2 and not app.exception
