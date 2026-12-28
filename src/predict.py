
import pandas as pd
import joblib

# Load trained model and scaler
model = joblib.load("models/random_forest_model.pkl")
scaler = joblib.load("models/scaler.pkl")


def predict_transaction(transaction):

    # Convert transaction into DataFrame
    transaction_df = pd.DataFrame([transaction])

    # Scale Time and Amount using our saved scaler
    transaction_df[["Time", "Amount"]] = scaler.transform(
        transaction_df[["Time", "Amount"]]
    )

    # Predict fraud probability
    fraud_probability = model.predict_proba(
        transaction_df
    )[0][1]

    # Classification using threshold 0.5
    prediction = 1 if fraud_probability >= 0.5 else 0

    result = {
        "fraud_probability": round(
            float(fraud_probability) * 100, 2
        ),
        "prediction": (
            "Fraudulent" if prediction == 1 else "Legitimate"
        ),
        "risk_level": (
            "High" if fraud_probability >= 0.5
            else "Low"
        )
    }

    return result


if __name__ == "__main__":

    # Load an example transaction
    data = pd.read_csv("dataset/creditcard.csv")

    # Select one actual fraudulent transaction
    sample = data[data["Class"] == 1].iloc[0]

    # Remove target column
    transaction = sample.drop("Class").to_dict()

    # Make prediction
    result = predict_transaction(transaction)

    print("\nFRAUD DETECTION RESULT")
    print("-" * 35)

    for key, value in result.items():
        print(f"{key}: {value}")
