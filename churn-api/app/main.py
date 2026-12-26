"""Churn prediction API."""
import json
import logging
import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, ConfigDict, Field
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

MODEL_DIR = Path(os.getenv("MODEL_DIR", Path(__file__).parent.parent / "model"))
log = logging.getLogger("uvicorn.error")

YesNo = Literal["Yes", "No"]
NetAddon = Literal["Yes", "No", "No internet service"]


class Customer(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No", "tenure": 2,
        "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
        "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
        "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Month-to-month",
        "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
        "MonthlyCharges": 70.7, "TotalCharges": 151.65}})

    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=120)
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: NetAddon
    OnlineBackup: NetAddon
    DeviceProtection: NetAddon
    TechSupport: NetAddon
    StreamingTV: NetAddon
    StreamingMovies: NetAddon
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal["Bank transfer (automatic)", "Credit card (automatic)",
                           "Electronic check", "Mailed check"]
    MonthlyCharges: float = Field(ge=0, le=1000, allow_inf_nan=False)
    TotalCharges: float | None = Field(default=None, ge=0, le=100000, allow_inf_nan=False)


class Prediction(BaseModel):
    churn_probability: float = Field(ge=0, le=1)
    will_churn: bool
    threshold: float
    model_name: str


def load_bundle(model_dir: Path) -> dict:
    """Rebuild the pipeline from its saved parts. Load only trusted files."""
    classifier = XGBClassifier()
    classifier.load_model(model_dir / "xgb_model.json")
    preprocessor = joblib.load(model_dir / "preprocessor.joblib")
    metadata = json.loads((model_dir / "metadata.json").read_text())
    return {"pipeline": Pipeline([("prep", preprocessor), ("model", classifier)]), **metadata}


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.bundle = load_bundle(MODEL_DIR)
    log.info("Loaded %s", app.state.bundle["model_name"])
    yield


app = FastAPI(title="Churn Prediction API", version="1.0.0", lifespan=lifespan)


api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(key: str | None = Depends(api_key_header)):
    expected = os.getenv("API_KEY")
    if not expected:
        raise HTTPException(status_code=503, detail="API_KEY is not configured on the server")
    if not key or not secrets.compare_digest(key.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction, dependencies=[Depends(require_api_key)])
def predict(customer: Customer, request: Request):
    bundle = request.app.state.bundle
    row = pd.DataFrame([customer.model_dump()])
    row["TotalCharges"] = row["TotalCharges"].astype(float)  # null becomes NaN for the imputer
    probability = float(bundle["pipeline"].predict_proba(row)[0, 1])
    return Prediction(churn_probability=probability,
                      will_churn=probability >= bundle["threshold"],
                      threshold=bundle["threshold"],
                      model_name=bundle["model_name"])
