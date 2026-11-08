import re

import pytest
from fastapi.testclient import TestClient

import eta_app

URL = "/v1/models/eta:predict"
GOOD = {"distance_km": 12.5, "n_stops": 4, "hour": 10, "weekday": 2,
        "traffic_index": 0.3, "rain": 0, "weight_kg": 5.0}


@pytest.fixture
def client():
    return TestClient(eta_app.app, raise_server_exceptions=False)


def row(**kw):
    r = dict(GOOD)
    r.update(kw)
    return r


def test_valid_request(client):
    r = client.post(URL, json={"instances": [GOOD]})
    assert r.status_code == 200
    body = r.json()
    assert len(body["predictions"]) == 1
    assert body["model_version"] == eta_app.VERSION
    p = body["predictions"][0]
    assert p > 0 and round(p, 1) == p


def test_batch_order_preserved(client):
    rows = [row(distance_km=d) for d in (2, 80, 30, 150)]
    batch = client.post(URL, json={"instances": rows}).json()["predictions"]
    singles = [client.post(URL, json={"instances": [x]}).json()["predictions"][0] for x in rows]
    assert batch == singles
    assert batch[1] > batch[0]  # 80 km should take longer than 2 km


def test_out_of_range(client):
    r = client.post(URL, json={"instances": [row(hour=24)]})
    assert r.status_code == 422
    body = r.json()
    assert body["error"] == "validation_failed"
    assert body["details"][0]["field"] == "instances.0.hour"


def test_missing_field(client):
    bad = dict(GOOD)
    del bad["weight_kg"]
    r = client.post(URL, json={"instances": [bad]})
    assert r.status_code == 422
    assert any("weight_kg" in d["field"] for d in r.json()["details"])


def test_wrong_type(client):
    r = client.post(URL, json={"instances": [row(n_stops="many")]})
    assert r.status_code == 422
    assert r.json()["details"][0]["field"] == "instances.0.n_stops"


def test_rain_and_weight_limits(client):
    assert client.post(URL, json={"instances": [row(rain=2)]}).status_code == 422
    assert client.post(URL, json={"instances": [row(weight_kg=0)]}).status_code == 422
    assert client.post(URL, json={"instances": [row(weight_kg=1000)]}).status_code == 200


def test_cross_field_infeasible(client):
    r = client.post(URL, json={"instances": [row(distance_km=151, n_stops=21)]})
    assert r.status_code == 422
    assert "infeasible" in r.json()["details"][0]["msg"]
    # each condition on its own is fine
    assert client.post(URL, json={"instances": [row(distance_km=150, n_stops=21)]}).status_code == 200
    assert client.post(URL, json={"instances": [row(distance_km=151, n_stops=20)]}).status_code == 200


def test_empty_batch(client):
    r = client.post(URL, json={"instances": []})
    assert r.status_code == 422


def test_batch_limits(client):
    assert client.post(URL, json={"instances": [GOOD] * 500}).status_code == 200
    assert client.post(URL, json={"instances": [GOOD] * 501}).status_code == 422


def test_request_id_echo(client):
    r = client.post(URL, json={"instances": [GOOD]}, headers={"X-Request-ID": "abc-123"})
    assert r.headers["X-Request-ID"] == "abc-123"
    assert r.json()["request_id"] == "abc-123"


def test_request_id_generated(client):
    r = client.post(URL, json={"instances": [GOOD]})
    rid = r.headers["X-Request-ID"]
    assert re.fullmatch(r"[0-9a-f-]{36}", rid)
    assert r.json()["request_id"] == rid


def test_request_id_on_error(client):
    r = client.post(URL, json={"instances": []}, headers={"X-Request-ID": "err-1"})
    assert r.status_code == 422
    assert r.headers["X-Request-ID"] == "err-1"
    assert r.json()["request_id"] == "err-1"
    r2 = client.post(URL, json={"instances": []})
    assert r2.json()["request_id"] == r2.headers["X-Request-ID"]


def test_metrics(client):
    client.post(URL, json={"instances": [GOOD]})
    client.post(URL, json={"instances": []})
    text = client.get("/metrics").text
    assert 'eta_requests_total{path="/v1/models/eta:predict",status="200"}' in text
    assert 'eta_requests_total{path="/v1/models/eta:predict",status="422"}' in text
    assert 'eta_request_latency_seconds_bucket{le="+Inf"}' in text
    assert len(re.findall(r"eta_request_latency_seconds_bucket\{le=", text)) >= 5
    assert "eta_request_latency_seconds_sum" in text
    assert "eta_request_latency_seconds_count" in text


def test_metrics_not_counted(client):
    client.get("/metrics")
    client.get("/metrics")
    assert 'path="/metrics"' not in client.get("/metrics").text


def test_healthz(client):
    r = client.get("/healthz")
    assert r.json() == {"status": "ok", "model_version": eta_app.VERSION}


def test_generic_500(client, monkeypatch):
    class Broken:
        def predict(self, X):
            raise RuntimeError("secret internal detail /opt/model.bin")

    monkeypatch.setattr(eta_app, "model", Broken())
    r = client.post(URL, json={"instances": [GOOD]}, headers={"X-Request-ID": "boom"})
    assert r.status_code == 500
    assert "secret" not in r.text and "RuntimeError" not in r.text
    assert r.json()["request_id"] == "boom"
    assert r.headers["X-Request-ID"] == "boom"
