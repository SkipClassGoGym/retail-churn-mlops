"""API tests. No CSV needed: only models/model.joblib.

Run from project root:  pytest -v
"""
import pytest
from fastapi.testclient import TestClient

from app.main import CustomerFeatures, app, ml_models
from dataset import FEATURES

VALID = {
    "Recency": 45,
    "Count_Invoice": 3,
    "Sum_TotalPrice": 520.5,
    "Count_Stock": 27,
    "Mean_TotalPriceSumPerInvoice": 173.5,
}


@pytest.fixture(scope="module")
def client():
    # `with` triggers lifespan -> model is loaded. Without `with`, ml_models stays empty.
    with TestClient(app) as c:
        yield c


# ---------- health ----------

def test_health(client):
    """GET /health -> 200, status 'healthy', model_loaded True."""
    response  = client.get("/health")

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True


# ---------- predict: happy path ----------

def test_predict_valid(client):
    """POST /predict với VALID -> 200, 0 <= churn_probability <= 1, churn là bool."""
    response = client.post('/predict',json = VALID)
    assert response.status_code == 200
    data = response.json()
    assert 0 <= data["churn_probability"] <=1
    assert isinstance (data["churn"], bool)


def test_predict_recent_buyer_lower_risk(client):
    """Sanity check: chỉ đổi Recency (2 vs 200), khách mua 
    gần đây phải có proba THẤP hơn."""

    recent = client.post("/predict", json ={**VALID, "Recency": 2}).json()
    old = client.post("/predict", json ={**VALID, "Recency": 200}).json()
    assert recent['churn_probability'] < old['churn_probability']


# ---------- predict: input sai -> 422 ----------

def test_predict_missing_field(client):
    """Thiếu field -> 422."""
    response = client.post("/predict", json ={k:v for k, v in VALID.items() if k !='Recency'})
    assert response.status_code == 422


def test_predict_negative_recency(client):
    """Recency âm -> 422."""
    wrong_value = VALID.copy()
    wrong_value['Recency'] = -100
    response = client.post("/predict", json =wrong_value)
    assert response.status_code == 422
    


def test_predict_zero_spend(client):
    """Sum_TotalPrice = 0 -> 422 (khớp với lọc net spend > 0 lúc train)."""
    response = client.post("/predict", json ={**VALID, 'Sum_TotalPrice':0})
    assert response.status_code == 422

# ---------- predict: model chưa load -> 503 ----------

def test_predict_model_not_loaded(monkeypatch):
    """Model chưa load -> 503."""
    monkeypatch.delitem(ml_models, "churn", raising =False)
    # không dùng with tránh load model
    client = TestClient(app)
    response = client.post("/predict", json =VALID)
    assert response.status_code == 503    


# ---------- UI ----------

def test_ui_served(client):
    """GET / -> 200, trả về trang HTML."""
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Retail Churn Predictor" in response.text


# ---------- contract ----------

def test_schema_matches_features():
    """Field của CustomerFeatures phải trùng (cả thứ tự) 
    với FEATURES dùng lúc train."""
    assert list(CustomerFeatures.model_fields) == FEATURES
