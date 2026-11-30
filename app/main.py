from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
from pathlib import Path
import numpy as np
from prometheus_client import Counter, generate_latest, CONTENT_TYPE_LATEST
from fastapi.responses import Response

app = FastAPI(
    title="Sentinel Fraud Detection API",
    description="API para predecir si una transaccion financiera es fraudulenta",
    version="1.0.0"
)

MODEL_PATH = Path(__file__).resolve().parent / "model.pkl"
model = joblib.load(MODEL_PATH)

# --- MÉTRICAS DE PROMETHEUS ---
PREDICTIONS_TOTAL = Counter(
    "predictions_total", 
    "Total de predicciones realizadas", 
    ["result"]
)
REQUEST_COUNT = Counter(
    "request_count_total", 
    "Total de peticiones recibidas", 
    ["endpoint", "method", "status_code"]
)

class TransactionData(BaseModel):
    step: int
    type: str
    amount: float
    oldbalanceOrg: float
    newbalanceOrig: float
    oldbalanceDest: float
    newbalanceDest: float
    nameDest: str
    nameOrig: str

@app.get("/")
def read_root():
    REQUEST_COUNT.labels(endpoint="/", method="GET", status_code=200).inc()
    return {"status": "ok", "message": "Sentinel Fraud Detection API funcionando"}

@app.get("/metrics")
def get_metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

@app.post("/predict")
def predict_fraud(transaction: TransactionData):
    try:
        data_dict = transaction.dict()
        df = pd.DataFrame([data_dict])
        
        df['hour_of_day'] = df['step'] % 24
        df['day_of_week'] = (df['step'] // 24) % 7
        df['is_merchant_dest'] = df['nameDest'].str.startswith('M').astype(int)
        df['is_round_amount'] = (df['amount'] % 1000 == 0).astype(int)
        df['amount_log'] = np.log1p(df['amount'])
        df['is_night_transaction'] = ((df['hour_of_day'] < 6) | (df['hour_of_day'] > 22)).astype(int)
        df['dest_is_merchant_and_transfer'] = ((df['is_merchant_dest'] == 1) & (df['type'] == 'TRANSFER')).astype(int)
        
        df = pd.get_dummies(df, columns=['type'], prefix='type')
        
        cols_to_drop = ['nameOrig', 'nameDest', 'isFlaggedFraud']
        df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])
        
        expected_columns = model.feature_names_in_
        df = df.reindex(columns=expected_columns, fill_value=0)

        prediction = model.predict(df)[0]
        probability = model.predict_proba(df)[0][1]
        
        # Registrar métrica
        result_label = "fraud" if prediction == 1 else "normal"
        PREDICTIONS_TOTAL.labels(result=result_label).inc()
        REQUEST_COUNT.labels(endpoint="/predict", method="POST", status_code=200).inc()

        return {
            "is_fraud": int(prediction),
            "fraud_probability": round(float(probability), 4),
            "message": "Fraude detectado" if prediction == 1 else "Transaccion normal"
        }
    except Exception as e:
        REQUEST_COUNT.labels(endpoint="/predict", method="POST", status_code=500).inc()
        raise HTTPException(status_code=500, detail=str(e))
