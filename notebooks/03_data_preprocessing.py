
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

import joblib
import os

# Load dataset
data = pd.read_csv("dataset/creditcard.csv")

print("Original Dataset Shape:", data.shape)

# Separate features and target
X = data.drop("Class", axis=1)
y = data["Class"]

# Split data BEFORE applying SMOTE
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nBefore SMOTE:")
print(y_train.value_counts())

# Scale Time and Amount
scaler = StandardScaler()

X_train[["Time", "Amount"]] = scaler.fit_transform(
    X_train[["Time", "Amount"]]
)

X_test[["Time", "Amount"]] = scaler.transform(
    X_test[["Time", "Amount"]]
)

# Handle class imbalance on training data only
smote = SMOTE(random_state=42)

X_train_resampled, y_train_resampled = smote.fit_resample(
    X_train, y_train
)

print("\nAfter SMOTE:")
print(y_train_resampled.value_counts())

print("\nTraining Shape:", X_train_resampled.shape)
print("Testing Shape:", X_test.shape)

# Save preprocessing artifacts
os.makedirs("models", exist_ok=True)

joblib.dump(scaler, "models/scaler.pkl")

np.savez_compressed(
    "models/processed_data.npz",
    X_train=X_train_resampled,
    X_test=X_test,
    y_train=y_train_resampled,
    y_test=y_test
)

print("\nPreprocessing completed successfully!")
