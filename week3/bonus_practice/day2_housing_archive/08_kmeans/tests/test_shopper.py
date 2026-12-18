from pathlib import Path
import runpy
import sys

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shopper import DATA, FEATURES, diagnostics, fit, max_groups, validate


def test_two_rounds():
    demo = runpy.run_path(str(ROOT / "02_kmeans_by_hand.py"))
    assign, move = demo["assign"], demo["move"]
    first = assign([[1, 1], [3, 2]])
    assert first == [["A"], list("BCDEF")]
    assert move(first) == [[1, 1], [5.8, 5.8]]
    second = assign(move(first))
    assert second == [list("ABC"), list("DEF")]
    assert move(second) == [[2, 2], [8, 8]]
    assert second == assign(move(second))


def test_profiles_and_scaling():
    people = validate(pd.read_csv(DATA))
    raw, _, _, _ = fit(people, 3, False)
    tagged, summary, inertia, quality = fit(people, 3)
    assert raw.segment.iloc[0] == raw.segment.iloc[8]
    assert tagged.segment.iloc[0] != tagged.segment.iloc[8]
    assert summary.shoppers.sum() == len(people)
    pd.testing.assert_frame_equal(summary[FEATURES], tagged.groupby("segment")[FEATURES].mean())
    assert inertia == pytest.approx(8.111, abs=.001)
    assert quality == pytest.approx(.720, abs=.001)
    people.shopper_id = [str(i) for i in range(len(people))]
    assert fit(people, 3)[0].segment.equals(tagged.segment)


def test_k_choices():
    data = validate(pd.read_csv(DATA))
    scores = diagnostics(data)
    assert scores.K.tolist() == list(range(1, 9))
    assert pd.isna(scores.silhouette.iloc[0])
    assert scores.inertia.is_monotonic_decreasing
    assert scores.loc[scores.silhouette.idxmax(), "K"] == 3
    with pytest.raises(ValueError):
        fit(data, 9)
    data = data.iloc[:3].copy()
    assert max_groups(data) == 2
    assert len(fit(data, 2)[1]) == 2


@pytest.mark.parametrize("column,value", [("orders", 0), ("orders", 1.2), ("spend_pkr", -1),
                                          ("days_since_order", 90), ("shopper_id", "S02"),
                                          ("orders", None), ("shopper_id", " ")])
def test_bad_rows(column, value):
    data = pd.read_csv(DATA).astype(object)
    data.loc[0, column] = value
    with pytest.raises(ValueError):
        validate(data)


def test_dashboard():
    app = AppTest.from_file(str(ROOT / "web/app.py"), default_timeout=30).run()
    assert not app.exception
    assert app.metric[2].value == "0.720"
    app.toggle[0].set_value(False).run()
    assert app.metric[2].value == "0.650"
    app.slider[0].set_value(4).run()
    assert len(app.dataframe[0].value) == 4
    app.selectbox[0].select("Spend (PKR)").run()
    app.selectbox[-1].select("Group 2").run()
    assert not app.exception
    assert app.dataframe[-1].value.segment.eq("Group 2").all()
