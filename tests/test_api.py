# tests/test_api.py - automated tests for the API with pytest
from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_root():
    r = client.get("/")

    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_health():
    r = client.get("/health")

    assert r.status_code == 200
    assert r.json()["status"] == "healthy"


def test_predict_setosa_valid():
    payload = {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2,
    }
    r = client.post("/predict", json=payload)

    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] == "setosa"
    assert 0.0 <= body["confidence"] <= 1.0


def test_predict_virginica_valid():
    payload = {
        "sepal_length": 6.7,
        "sepal_width": 3.0,
        "petal_length": 5.2,
        "petal_width": 2.3,
    }
    r = client.post("/predict", json=payload)

    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] == "virginica"
    assert 0.0 <= body["confidence"] <= 1.0


def test_predict_invalid_type():
    payload = {
        "sepal_length": "abc",
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2,
    }
    r = client.post("/predict", json=payload)

    assert r.status_code == 422


def test_predict_missing_field():
    payload = {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
    }
    r = client.post("/predict", json=payload)

    assert r.status_code == 422
