from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from predict import predict_record

MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"

app = FastAPI(title="Bank Marketing Subscription API", version="1.0")
_pipeline = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


class CustomerInput(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    age: int = Field(..., ge=18, le=120)
    job: str = Field(..., min_length=1)
    marital: str = Field(..., min_length=1)
    education: str = Field(..., min_length=1)
    default: str = Field(..., min_length=1)
    housing: str = Field(..., min_length=1)
    loan: str = Field(..., min_length=1)
    contact: str = Field(..., min_length=1)
    month: str = Field(..., min_length=1)
    day_of_week: str = Field(..., min_length=1)
    campaign: int = Field(..., ge=1, le=200)
    pdays: int = Field(..., ge=0, le=999)
    previous: int = Field(..., ge=0, le=200)
    poutcome: str = Field(..., min_length=1)
    emp_var_rate: float = Field(..., alias="emp.var.rate", ge=-20, le=20)
    cons_price_idx: float = Field(..., alias="cons.price.idx", ge=50, le=200)
    cons_conf_idx: float = Field(..., alias="cons.conf.idx", ge=-100, le=100)
    euribor3m: float = Field(..., ge=0, le=30)
    nr_employed: float = Field(..., alias="nr.employed", ge=1000, le=20000)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _pipeline is not None}


@app.post("/predict")
def predict(
    customer: CustomerInput,
    threshold: float = Query(0.5, gt=0.0, lt=1.0),
):
    global _pipeline
    if _pipeline is None:
        if not MODEL_PATH.exists():
            raise HTTPException(status_code=503, detail="model.joblib not found. Run training.ipynb first.")
        _pipeline = joblib.load(MODEL_PATH)

    try:
        payload = customer.model_dump(by_alias=True)
        return predict_record(payload, threshold=threshold, pipeline=_pipeline)
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err))
