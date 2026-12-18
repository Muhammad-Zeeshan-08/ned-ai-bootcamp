from pathlib import Path
import sys
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from detective import DATA, audit, compare, leak_demo, mae


def test_which_fields_leak():
    assert audit(["Floor area", "Bedrooms"]) == []
    assert audit(["Price per sq ft", "Fee at 2% of price"]) == ["Price per sq ft", "Fee at 2% of price"]


def test_baseline_and_shortcut():
    rows = compare(pd.read_csv(DATA))
    assert mae(rows, "baseline") == 4
    assert mae(rows, "size_rule") < 4
    rows["shortcut"] = leak_demo(rows)
    assert mae(rows, "shortcut") == pytest.approx(0)


def test_held_out_prices_do_not_change_guesses():
    homes = pd.read_csv(DATA)
    before = compare(homes)
    homes.loc[homes.split != "train", "price_m"] = 999
    assert before[["baseline", "size_rule"]].equals(compare(homes)[["baseline", "size_rule"]])


def test_demo():
    app = AppTest.from_file(str(ROOT / "web/app.py"), default_timeout=20).run()
    app.multiselect[0].select("Price per sq ft")
    app.button[0].click().run()
    assert app.error
    app.toggle[0].set_value(True).run()
    assert app.metric[-1].value == "0.000 M"
    app.button[-1].click().run()
    assert app.info and not app.exception
