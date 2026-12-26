import pytest
from fastapi.testclient import TestClient

from app.main import Customer, app

SAMPLE = Customer.model_config["json_schema_extra"]["example"]


@pytest.fixture(scope="module")
def client():
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("API_KEY", "test-key")
        with TestClient(app, headers={"X-API-Key": "test-key"}) as c:
            yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_predict_schema(client):
    r = client.post("/predict", json=SAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"churn_probability", "will_churn", "threshold", "model_name"}
    assert 0 <= body["churn_probability"] <= 1
    assert body["will_churn"] == (body["churn_probability"] >= body["threshold"])


def test_missing_total_charges_is_allowed(client):
    assert client.post("/predict", json={**SAMPLE, "TotalCharges": None}).status_code == 200


def test_missing_required_field(client):
    payload = {k: v for k, v in SAMPLE.items() if k != "tenure"}
    assert client.post("/predict", json=payload).status_code == 422


@pytest.mark.parametrize("change", [
    {"tenure": -1}, {"Contract": "Weekly"}, {"MonthlyCharges": "abc"},
    {"SeniorCitizen": 2}, {"unknown_field": 1},
])
def test_invalid_input(client, change):
    assert client.post("/predict", json={**SAMPLE, **change}).status_code == 422


@pytest.mark.parametrize("key", ["", "wrong-key"])
def test_bad_api_key(client, key):
    assert client.post("/predict", json=SAMPLE, headers={"X-API-Key": key}).status_code == 401


def test_server_without_key_refuses(client, monkeypatch):
    monkeypatch.delenv("API_KEY")
    assert client.post("/predict", json=SAMPLE).status_code == 503
