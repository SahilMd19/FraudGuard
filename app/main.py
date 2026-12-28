
from fastapi import FastAPI
from pydantic import BaseModel
from src.predict import predict_transaction

# Create FastAPI application
app = FastAPI(
    title="AI-Powered Financial Fraud Detection API",
    description="Machine Learning API for detecting fraudulent transactions",
    version="1.0.0"
)


# Transaction input structure
class Transaction(BaseModel):
    Time: float
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float


# Home endpoint
@app.get("/")
def home():
    return {
        "message": "AI-Powered Financial Fraud Detection API is running!"
    }


# Health check endpoint
@app.get("/health")
def health():
    return {
        "status": "healthy"
    }


# Fraud prediction endpoint
@app.post("/predict")
def predict(transaction: Transaction):
    transaction_data = transaction.model_dump()

    result = predict_transaction(transaction_data)

    return result
