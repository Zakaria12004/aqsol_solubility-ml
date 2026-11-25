import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app

@pytest.fixture
def client(bundle_path):
    with TestClient(create_app(bundle_path)) as c:
        yield c

def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "OK"

def test_predict(client):
    r = client.post("/predict", json={"smiles": "OCC"})
    assert r.status_code == 200
    assert r.json()["log_s"] == pytest.approx(-1.5)
    assert r.json()["canonical"] == "CCO"

def test_422(client):
    assert client.post("/predict", json={"smiles": "bad!!"}).status_code == 422

def test_failed(client):
    assert client.post("/predict", json={}).status_code == 422

def test_failure(client):
    r = client.post("/predict/batch", json={"smiles": ["CCO", "bad!!"]})
    assert r.status_code == 200
    items = r.json()
    assert items[0]["log_s"] is not None    
    assert items[1]["log_s"] is None and items[1]["error"]  
    