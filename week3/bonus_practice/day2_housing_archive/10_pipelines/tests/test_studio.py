from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from studio import DATA, FEATURES, build, clean_inputs, fit_and_check, inspect


def test_practice_row():
    data = pd.read_csv(DATA / "practice.csv")
    pipe = build(numbers=["sqft"], neighbours=1).fit(data[["sqft", "area"]], data.price_m)
    row = pd.DataFrame({"area": ["Clifton"], "sqft": [1050]})
    assert pipe["prepare"].transform(row)[0] == pytest.approx([250/600, 1, 0])
    assert pipe.predict(row)[0] == 25


@pytest.mark.parametrize("fill,scale", [("median", "Min-Max"), ("mean", "Standard")])
def test_fit_and_reuse(fill, scale):
    data = pd.read_csv(DATA / "homes.csv")
    model, folds = fit_and_check(data, fill, scale, 3)
    for i, (train, valid) in enumerate(KFold(3, shuffle=True, random_state=42).split(data)):
        assert folds.sqft_fill[i] == pytest.approx(data.iloc[train].sqft.agg(fill))
    batch = clean_inputs(pd.read_csv(DATA / "new_homes.csv"))
    filled, matrix, report = inspect(model, batch)
    assert matrix.shape == (5, 5) and not matrix.isna().any().any()
    assert filled.area[3] == "Gulshan"
    assert matrix.iloc[3, 2:].sum() == 1
    assert matrix.iloc[4, 2:].sum() == 0
    assert report.unseen_area.tolist() == [False, False, False, False, True]
    assert report.estimate_m.to_numpy() == pytest.approx(model["price"].predict(matrix.to_numpy()))
    assert report.estimate_m[0] == pytest.approx(model.predict(batch.iloc[[0]])[0])
    batch.loc[1, "sqft"] = 50000
    assert inspect(model, batch)[1].iloc[0].tolist() == pytest.approx(matrix.iloc[0].tolist())


@pytest.mark.parametrize("values", [[0, 2, "A"], ["bad", 2, "A"], [1000, 1.5, "B"],
                                    [1000, -1, "B"], [np.nan, np.nan, " "]])
def test_invalid(values):
    with pytest.raises(ValueError):
        clean_inputs(pd.DataFrame([values], columns=FEATURES))


def test_schema():
    with pytest.raises(ValueError, match="Missing columns"):
        clean_inputs(pd.DataFrame({"sqft": [900]}))
    row = pd.DataFrame({"sqft": [900], "bedrooms": [2], "area": [None], "price_m": [999]})
    assert list(clean_inputs(row)) == FEATURES


def test_app():
    app = AppTest.from_file(str(ROOT / "web/app.py"), default_timeout=30).run()
    assert not app.exception
    app.selectbox[0].select("New Town").run()
    assert app.warning and len(app.dataframe[-1].value) == 5
    app.checkbox[0].check()
    app.radio[1].set_value("Standard").run()
    assert not app.exception
    app.selectbox[0].select("Blank").run()
    assert not app.exception and len(app.metric) == 1
