import sys
from pathlib import Path
from unittest.mock import Mock

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api import create_app
from housing import save_api_model, train

HOME = {"sqft": 1050, "bedrooms": 2, "area": "Clifton"}


def test_practice_round_trip(tmp_path):
    pipeline = train(practice=True)
    homes = pd.DataFrame([[1050, "Clifton"], [1200, "Gulshan"], [1400, "Clifton"]],
                         columns=["sqft", "area"])
    assert pipeline.predict(homes).tolist() == [25, 20, 33]
    path = tmp_path / "practice.joblib"
    joblib.dump(pipeline, path)
    restored = joblib.load(path)
    assert restored.predict(homes).tolist() == [25, 20, 33]
    assert restored["prepare"].transform(homes)[0] == pytest.approx([250/600, 1, 0])


@pytest.fixture(scope="module")
def artifact(tmp_path_factory):
    return save_api_model(tmp_path_factory.mktemp("models") / "homes-v1.joblib")


def test_one_load_many_requests(artifact, monkeypatch):
    load = Mock(wraps=joblib.load)
    monkeypatch.setattr(joblib, "load", load)
    with TestClient(create_app(artifact)) as client:
        assert client.get("/").url.path == "/docs"
        assert client.get("/health").json()["status"] == "ready"
        for area, size, price in [("Clifton", 1050, 24.667), ("Gulshan", 1050, 17.333), ("PECHS", 950, 19)]:
            reply = client.post("/predict", json={**HOME, "area": area, "sqft": size})
            assert reply.status_code == 200
            assert reply.json() == {"estimate_million_pkr": price, "model_version": "homes-v1"}
        for size, bedrooms in [(800, 2), (1600, 4)]:
            assert client.post("/predict", json={**HOME, "sqft": size, "bedrooms": bedrooms}).status_code == 200
    load.assert_called_once_with(artifact)


def test_rejections_skip_model(artifact):
    app = create_app(artifact)
    with TestClient(app) as client:
        app.state.pipeline.predict = Mock(side_effect=AssertionError("Invalid input reached model"))
        for change in [{"sqft": -50}, {"sqft": 1601}, {"sqft": "1050"}, {"sqft": True},
                       {"bedrooms": 2.5}, {"bedrooms": 1}, {"bedrooms": 5},
                       {"area": "Downtown"}, {"price_m": 25}]:
            reply = client.post("/predict", json={**HOME, **change})
            assert reply.status_code == 422
            assert reply.json()["detail"][0]["loc"][-1] == next(iter(change))
        assert client.post("/predict", json={"sqft": 1050, "area": "Clifton"}).status_code == 422
        assert client.post("/predict", content="{", headers={"Content-Type": "application/json"}).status_code == 422


def test_startup_checks(tmp_path):
    path = tmp_path / "homes-v1.joblib"
    with pytest.raises(RuntimeError, match="Missing pipeline"), TestClient(create_app(path)):
        pass
    joblib.dump(train(practice=True), path)
    with pytest.raises(RuntimeError, match="Wrong pipeline inputs"), TestClient(create_app(path)):
        pass
