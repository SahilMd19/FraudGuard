from pathlib import Path

import joblib
import pandas as pd

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "random_forest_model.pkl"
SCALER_PATH = BASE_DIR / "models" / "scaler.pkl"
DATASET_PATH = BASE_DIR / "dataset" / "creditcard.csv"

FEATURE_NAMES = (
    ["Time"]
    + [f"V{i}" for i in range(1, 29)]
    + ["Amount"]
)

# Load trained model and scaler
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)


def predict_transaction(transaction):

    transaction_df = pd.DataFrame(
        [transaction],
        columns=FEATURE_NAMES
    )

    transaction_df[["Time", "Amount"]] = scaler.transform(
        transaction_df[["Time", "Amount"]]
    )

    fraud_probability = model.predict_proba(
        transaction_df
    )[0][1]

    prediction = 1 if fraud_probability >= 0.5 else 0

    return {
        "fraud_probability": round(
            float(fraud_probability) * 100, 2
        ),
        "prediction": (
            "Fraudulent" if prediction == 1 else "Legitimate"
        ),
        "risk_level": (
            "High" if fraud_probability >= 0.5 else "Low"
        )
    }


if __name__ == "__main__":
    data = pd.read_csv(DATASET_PATH)

    sample = data[data["Class"] == 1].iloc[0]
    transaction = sample.drop("Class").to_dict()

    result = predict_transaction(transaction)

    print("\nFRAUD DETECTION RESULT")
    print("-" * 35)

    for key, value in result.items():
        print(f"{key}: {value}")
