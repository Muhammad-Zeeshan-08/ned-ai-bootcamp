from pathlib import Path
import runpy
import sys

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from loanlens import FEATURES, LABELS, accuracy, fit, load, trace


def test_rental_rules():
    shortlist = runpy.run_path(str(ROOT / "01_rental_tree.py"))["shortlist"]
    assert shortlist(60, 40) == "Shortlist"
    assert shortlist(61, 40) == shortlist(60, 41) == "Skip"
    gini = runpy.run_path(str(ROOT / "02_learn_the_questions.py"))["gini"]
    assert gini([1, 1, 1, 1, 0, 0]) == pytest.approx(4 / 9)
    assert gini([1, 1]) == 0


@pytest.mark.parametrize("depth,training,validation", [(1,16,5), (2,18,8), (3,19,7), (4,20,5)])
def test_model_and_path(depth, training, validation):
    cases = load()
    model = fit(cases, depth)
    assert accuracy(model, cases, "train") == training / 20
    assert accuracy(model, cases, "validation") == validation / 8
    for row, predicted, node in zip(cases.itertuples(), model.predict(cases[FEATURES]), model.apply(cases[FEATURES])):
        path, leaf, label = trace(model, row.income_k, row.debt_k)
        assert leaf == node and label == LABELS[predicted]
        assert len(path) <= depth


def test_test_labels_excluded():
    rows = load()
    assert rows.id.is_unique
    tree = fit(rows, 2)
    assert accuracy(tree, rows, "test") == 7 / 8
    rows.loc[rows.split != "train", "recorded_yes"] = 0
    assert (fit(rows, 2).predict(rows[FEATURES]) == tree.predict(rows[FEATURES])).all()


def test_loanlens_app():
    app = AppTest.from_file(str(ROOT / "web/app.py"), default_timeout=20).run()
    assert not app.exception
    assert app.metric[-1].value == "Yes"
    app.slider[2].set_value(30).run()
    assert app.metric[-1].value == "No"
    app.slider[0].set_value(4).run()
    assert app.metric[1].value == "62.5%"
    app.button[0].click().run()
    assert app.slider[0].disabled
    assert len(app.dataframe[-1].value) == 8 and not app.exception
