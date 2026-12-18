from pathlib import Path
import sys
import json

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from homevote import FEATURES, evaluate, load, train, votes
from export_playground import OUTPUT


def walk(node, row):
    while isinstance(node, list):
        feature, cutoff, yes, no = node
        node = yes if row[feature] <= cutoff else no
    return node


@pytest.mark.parametrize("count", [3, 5, 9, 15])
def test_browser_and_python_agree(count):
    data = json.loads(OUTPUT.read_text().split(" = ", 1)[1].strip().rstrip(";"))
    homes = load()
    single, forest = train(homes, count)
    validation = homes[homes.split == "validation"]
    assert data["validation"] == validation[FEATURES + ["fits"]].values.tolist()
    for model, group in [(single, [data["single"]]), (forest, data["trees"][:count])]:
        shares = [sum(walk(tree, row) for tree in group) / len(group) for row in data["validation"]]
        assert shares == pytest.approx(model.predict_proba(validation[FEATURES])[:, 1])


def test_draws_and_votes():
    homes = load()
    _, forest = train(homes, 5)
    samples = forest.estimators_samples_
    assert all(len(set(sample)) < len(sample) == 72 for sample in samples)
    assert len(set(map(tuple, samples))) == 5
    home = pd.DataFrame([[1050, 6, 10]], columns=FEATURES)
    details = votes(forest, home)
    assert details.first_question.nunique() > 1
    assert details.yes_share.mean() == pytest.approx(forest.predict_proba(home)[0, 1])


def test_fair_split():
    homes = load()
    assert homes.home.is_unique
    assert homes.split.value_counts().to_dict() == {"train": 72, "validation": 20, "test": 20}
    single, forest = train(homes, 5)
    assert evaluate(single, homes, "validation")[0]["F1"] == pytest.approx(20 / 27)
    assert evaluate(forest, homes, "validation")[0]["F1"] == pytest.approx(.8)
    homes.loc[homes.split != "train", "fits"] = 0
    _, again = train(homes, 5)
    assert (again.predict_proba(homes[FEATURES]) == forest.predict_proba(homes[FEATURES])).all()
    with pytest.raises(ValueError):
        train(homes, 0)


def test_homevote():
    app = AppTest.from_file(str(ROOT / "web/app.py"), default_timeout=20).run()
    assert not app.exception
    assert len(app.dataframe[0].value) == 5
    app.select_slider[0].set_value(9).run()
    assert len(app.dataframe[0].value) == 9
    app.selectbox[0].select(3).run()
    app.button[0].click().run()
    assert app.select_slider[0].disabled and app.radio[0].disabled
    assert len(app.dataframe[-1].value) == 20
    assert app.dataframe[-1].value.trees.eq(9).all()
    assert not app.exception
