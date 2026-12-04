"""FastAPI service: predict churn probability for one customer.

Run:  uvicorn app.main:app --reload      (from project root)
Docs: http://127.0.0.1:8000/docs
"""
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from dataset import FEATURES

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "model.joblib"
UI_PATH = Path(__file__).resolve().parent / "static" / "index.html"
THRESHOLD = 0.5

ml_models = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    ml_models["churn"] = joblib.load(MODEL_PATH)
    yield
    ml_models.clear()


app = FastAPI(title="Retail Churn API", version="1.0.0", lifespan=lifespan)


class CustomerFeatures(BaseModel):
    """Input của /predict. Tên field PHẢI trùng FEATURES trong dataset.py."""
    Recency: int = Field(ge=0)
    Count_Invoice: int = Field(ge=1)
    Sum_TotalPrice: float = Field(gt=0)  # same filter as dataset.py: net spend > 0
    Count_Stock: int = Field(ge=1)
    Mean_TotalPriceSumPerInvoice: float = Field(gt=0)


class PredictionOut(BaseModel):
    churn_probability: float
    churn: bool


@app.get("/", include_in_schema=False)
def ui():
    return FileResponse(UI_PATH)


@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": "churn" in ml_models}


@app.post("/predict", response_model=PredictionOut)
def predict(customer: CustomerFeatures):
    if "churn" not in ml_models:
        raise HTTPException(status_code=503, detail="Model not loaded")

    X = pd.DataFrame([customer.model_dump()])[FEATURES]
    proba = ml_models["churn"].predict_proba(X)[0, 1]

    return PredictionOut(churn_probability=round(float(proba), 4), churn=bool(proba >= THRESHOLD))

