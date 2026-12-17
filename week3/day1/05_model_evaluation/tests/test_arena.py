from pathlib import Path
import sys

import pytest
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from arena import load, train, evaluate, metrics


def test_accuracy_trap():
    truth = [1, 1] + [0] * 18
    empty = metrics(truth, [0] * 20)
    assert empty["accuracy"] == .9 and empty["recall"] == 0
    assert empty["precision"] is None and empty["f1"] == 0
    five = metrics(truth, [1] * 5 + [0] * 15)
    assert five["accuracy"] == .85 and five["recall"] == 1
    assert metrics([0, 0], [0, 0])["f1"] is None


def test_validation_example_and_matrix_order():
    homes = load()
    model = train(homes)["Logistic regression"]
    scores, rows = evaluate(model, homes, "validation", .5)
    assert rows.result.tolist() == ["TP", "TP", "FP", "TP", "FP", "FN", "TN", "TN"]
    assert scores == {"TP": 3, "FN": 1, "FP": 2, "TN": 2,
                      "accuracy": .625, "precision": .6, "recall": .75, "f1": 2/3}


@pytest.mark.parametrize("cutoff", [.05, .3, .5, .8, .95])
def test_scores_match_sklearn(cutoff):
    homes = load()
    for model in train(homes).values():
        scores, rows = evaluate(model, homes, "validation", cutoff)
        for key, reference in [("accuracy", accuracy_score), ("precision", precision_score),
                               ("recall", recall_score), ("f1", f1_score)]:
            assert scores[key] == pytest.approx(reference(rows.fits, rows.call))


def test_holdout():
    homes = load()
    assert homes.home.is_unique
    assert homes.groupby("split").size().to_dict() == {"test":10, "train":28, "validation":8}
    original = train(homes)
    homes.loc[homes.split == "test", "fits"] = 0
    for name, model in train(homes).items():
        assert evaluate(model, homes, "validation", .5)[0] == evaluate(original[name], homes, "validation", .5)[0]


def test_web_round():
    app = AppTest.from_file(str(ROOT / "web/app.py"), default_timeout=20).run()
    assert not app.exception
    assert "Decision tree leads" in app.info[0].value
    app.slider[0].set_value(30).run()
    assert "Logistic regression leads" in app.info[0].value
    app.selectbox[0].select("recall").run()
    assert "Tie" in app.info[0].value
    app.radio[0].set_value("Decision tree").run()
    app.button[0].click().run()
    assert app.slider[0].disabled and app.radio[0].disabled and app.selectbox[0].disabled
    assert "Decision tree at 30%" in app.subheader[-1].value
    assert len(app.dataframe[-1].value) == 10 and not app.exception
