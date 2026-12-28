
import pandas as pd
import joblib
import shap

# Load the trained Random Forest model
model = joblib.load("models/random_forest_model.pkl")

# Load the original dataset
data = pd.read_csv("dataset/creditcard.csv")

# Prepare feature names
feature_names = data.drop(columns=["Class"]).columns.tolist()

# Create SHAP explainer
explainer = shap.TreeExplainer(model)


def explain_transaction(transaction):
    """
    Explain the Random Forest prediction
    using SHAP feature contributions.
    """

    transaction_df = pd.DataFrame(
        [transaction],
        columns=feature_names
    )

    # Apply the same scaling used during model training
    scaler = joblib.load("models/scaler.pkl")

    transaction_df[["Time", "Amount"]] = scaler.transform(
        transaction_df[["Time", "Amount"]]
    )

    # Generate SHAP values
    shap_values = explainer(transaction_df)

    # Extract contributions for the fraud class
    fraud_contributions = shap_values.values[0, :, 1]

    results = pd.DataFrame({
        "Feature": feature_names,
        "SHAP Value": fraud_contributions
    })

    results["Impact"] = results["SHAP Value"].apply(
        lambda value: "Increases fraud risk"
        if value > 0 else "Decreases fraud risk"
    )

    results = results.reindex(
        results["SHAP Value"].abs().sort_values(
            ascending=False
        ).index
    )

    return results.head(10)


if __name__ == "__main__":

    # Select a known fraudulent transaction
    sample = data[data["Class"] == 1].iloc[0]

    transaction = sample.drop("Class").to_dict()

    explanation = explain_transaction(transaction)

    print("\nSHAP EXPLANATION")
    print("-" * 55)
    print(explanation.to_string(index=False))
