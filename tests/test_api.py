from fastapi.testclient import TestClient

from serving.app import app


class FakePredictor:
    def predict(self, subject: str | None, body: str | None):
        if not (subject or "").strip() and not (body or "").strip():
            raise ValueError("Ticket subject and body cannot both be empty.")
        return {"queue": "Technical Support", "confidence": 0.91}


def test_health():
    client = TestClient(app)
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_predict_success():
    app.state.predictor = FakePredictor()
    client = TestClient(app)
    res = client.post(
        "/predict",
        json={"subject": "Server down", "body": "Cannot connect to API."},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["queue"] == "Technical Support"
    assert 0.0 <= data["confidence"] <= 1.0


def test_predict_empty_returns_400():
    app.state.predictor = FakePredictor()
    client = TestClient(app)
    res = client.post("/predict", json={"subject": "  ", "body": ""})
    assert res.status_code == 400
