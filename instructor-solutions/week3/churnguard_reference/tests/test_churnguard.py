"""Checks that should pass before and after students extend the starter."""
import sys
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import churn_api as api
from service import ROOT, predict, read_batch, validate
from train import DATA, SEED, fit, metrics, split
from workshop import FIELDS, candidates, engineer

SAMPLE = ROOT / "data/new_accounts.csv"


def test_no_leakage_and_reproducibility():
    rows = pd.read_csv(DATA)
    a, b, c = split(rows)
    assert [len(a), len(b), len(c)] == [6000, 2000, 2000]
    assert len(set(a.account_id) | set(b.account_id) | set(c.account_id)) == 10000
    assert split(rows)[0].index.equals(a.index)
    assert not {"account_id", "region", "churn", "closure_reason"} & set(engineer(a).columns)
    with pytest.raises(ValueError):
        split(pd.concat([rows, rows.head(1)]))


def test_mistakes():
    stats = metrics([0, 0, 1, 1], np.array([.1, .6, .2, .9]), .5)
    assert stats["tp"] == stats["fp"] == stats["tn"] == stats["fn"] == 1
    assert stats["f1"] == .5


def test_bad_inputs():
    with pytest.raises(ValueError, match="Data row 2"):
        validate(read_batch(ROOT / "data/invalid.csv"))
    with pytest.raises(ValueError):
        validate(read_batch(SAMPLE).assign(churn=1))
    with pytest.raises(ValueError):
        read_batch(BytesIO(SAMPLE.read_bytes().replace(b"Monthly,", b"Monthly,1,")))
    with pytest.raises(ValueError):
        validate(pd.concat([read_batch(SAMPLE)] * 334))


def test_round_trip_and_api(tmp_path, monkeypatch):
    train, _, _ = split(pd.read_csv(DATA))
    examples = read_batch(SAMPLE)
    for name, config in candidates(SEED).items():
        model, _ = fit(train.head(600), *config)
        b = dict(name=name, threshold=.35, pipeline=model)
        path = tmp_path / "test.joblib"
        joblib.dump(b, path)
        result = predict(joblib.load(path), examples)
        pd.testing.assert_frame_equal(result, predict(b, examples))
        assert model.feature_names_in_.tolist() == FIELDS
        assert result.risk.between(0, 1).all()
        assert len(predict(b, examples.tail(1))) == 1
    monkeypatch.setattr(api, "load", lambda: joblib.load(path))
    with TestClient(api.app) as client:
        home = examples.to_dict("records")[0]
        assert client.post("/predict", json=home).json()["risk"] == pytest.approx(result.risk.iloc[0])
        assert client.post("/predict", json={**home, "tickets": -1}).status_code == 422
        assert client.post("/predict", json={**home, "churn": 1}).status_code == 422
