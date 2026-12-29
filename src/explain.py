from pathlib import Path

import joblib
import pandas as pd
import shap

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Model paths
MODEL_PATH = BASE_DIR / "models" / "random_forest_model.pkl"
SCALER_PATH = BASE_DIR / "models" / "scaler.pkl"
DATASET_PATH = BASE_DIR / "dataset" / "creditcard.csv"

# Dataset feature names (30 input features)
FEATURE_NAMES = (
    ["Time"]
    + [f"V{i}" for i in range(1, 29)]
    + ["Amount"]
)

# Load trained model and create SHAP explainer
model = joblib.load(MODEL_PATH)
explainer = shap.TreeExplainer(model)

# Load scaler
scaler = joblib.load(SCALER_PATH)


def explain_transaction(transaction):
    """
    Explain a Random Forest fraud prediction using SHAP.
    """

    transaction_df = pd.DataFrame(
        [transaction],
        columns=FEATURE_NAMES
    )

    # Apply the same preprocessing used during training
    transaction_df[["Time", "Amount"]] = scaler.transform(
        transaction_df[["Time", "Amount"]]
    )

    # Generate SHAP values
    shap_values = explainer(transaction_df)

    # Extract fraud-class contributions
    fraud_contributions = shap_values.values[0, :, 1]

    results = pd.DataFrame({
        "Feature": FEATURE_NAMES,
        "SHAP Value": fraud_contributions
    })

    results["Impact"] = results["SHAP Value"].apply(
        lambda value: (
            "Increases fraud risk"
            if value > 0
            else "Decreases fraud risk"
        )
    )

    results = results.reindex(
        results["SHAP Value"].abs().sort_values(
            ascending=False
        ).index
    )

    return results.head(10)


if __name__ == "__main__":
    # Dataset is only needed for this standalone test.
    data = pd.read_csv(DATASET_PATH)

    sample = data[data["Class"] == 1].iloc[0]
    transaction = sample.drop("Class").to_dict()

    explanation = explain_transaction(transaction)

    print("\nSHAP EXPLANATION")
    print("-" * 55)
    print(explanation.to_string(index=False))
