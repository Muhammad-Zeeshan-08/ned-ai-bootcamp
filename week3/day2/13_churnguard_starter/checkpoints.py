"""Run explicitly with python -m pytest -q checkpoints.py as you finish each task."""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from service import ROOT, read_batch
from workshop import candidates, choose, engineer, flag, prepare


def test_1_usage_change():
    examples = read_batch(ROOT / "data/new_accounts.csv")
    assert "drop_gb" in engineer(examples), "Add the usage change to engineer()"
    assert engineer(examples).drop_gb.tolist() == [52, -10, 7]


def test_2_use_all_clues():
    frame = engineer(read_batch(ROOT / "data/new_accounts.csv"))
    transform = prepare().fit(frame)
    names = {name.split("__")[-1] for name in transform.get_feature_names_out()}
    assert {"drop_gb", "tickets", "monthly_pkr", "tenure_months"} <= names
    assert {"contract_Annual", "autopay_Yes"} <= names
    assert np.isfinite(transform.transform(frame)).all()


def test_3_competitors():
    models = candidates(42)
    types = {type(item[0]) for item in models.values()}
    assert {DummyClassifier, LogisticRegression, DecisionTreeClassifier} <= types
    assert any(len(values) > 1 for _, grid in models.values() for values in grid.values())


def test_4_decision():
    assert flag(np.array([.29, .30, .31]), .30).tolist() == [False, True, True]
    poor = dict(name="Majority", f1=0, precision=0, recall=0, flagged=0, threshold=.5)
    better = dict(name="Tree", f1=.5, precision=.5, recall=.5, flagged=10, threshold=.3)
    assert choose([poor, better]) == better


def test_5_lock_and_report():
    import json
    folder = ROOT / "artifacts"
    assert (folder / "results.json").exists(), "Run training first"
    report = json.loads((folder / "results.json").read_text())
    assert report["test"], "Finish validation and document your choice before --final"
    assert report["test"]["tp"] + report["test"]["fn"] > 0
    assert report["name"] != "Majority"
    assert (folder / "model-card.md").exists()
