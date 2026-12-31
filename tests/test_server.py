import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier

from src.serving import server


@pytest.fixture
def client(tracking, monkeypatch):
    monkeypatch.setattr(server, "model", None)
    monkeypatch.setattr(server, "model_version", None)
    with TestClient(server.app) as c:
        yield c


@pytest.fixture
def trained(monkeypatch):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 3))
    y = (X[:, 0] > 0).astype(int)
    model = RandomForestClassifier(n_estimators=5, random_state=0).fit(X, y)
    monkeypatch.setattr(server, "model", model)
    monkeypatch.setattr(server, "model_version", "1")
    return model


def test_health_without_registered_model(client):
    assert client.get("/health").json() == {
        "status": "healthy",
        "model_loaded": False,
        "model_version": None,
    }
    assert client.post("/predict", json={"features": [1, 2, 3]}).status_code == 503
    assert client.post("/batch_predict", json=[[1, 2, 3]]).status_code == 503


def test_predict(client, trained):
    body = client.post("/predict", json={"features": [2.0, 0.0, 0.0]}).json()
    assert body["prediction"] == 1
    assert 0.5 <= body["probability"] <= 1
    assert body["model_version"] == "1"


def test_batch_predict(client, trained):
    body = client.post("/batch_predict", json=[[2.0, 0, 0], [-2.0, 0, 0]]).json()
    assert body["predictions"] == [1, 0]
    assert body["count"] == 2


def test_unknown_model_version(client, trained):
    resp = client.post("/predict", json={"features": [1, 2, 3], "model_version": "99"})
    assert resp.status_code == 404


def test_model_info(client):
    assert client.get("/model_info").json()["model_type"] == "RandomForestClassifier"
