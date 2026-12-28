
import numpy as np
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score
)

# Load preprocessed data
data = np.load("models/processed_data.npz")

X_train = data["X_train"]
X_test = data["X_test"]
y_train = data["y_train"]
y_test = data["y_test"]

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

# --------------------------------
# MODEL 1: LOGISTIC REGRESSION
# --------------------------------

print("\nTraining Logistic Regression...")

log_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

log_model.fit(X_train, y_train)

log_predictions = log_model.predict(X_test)
log_probabilities = log_model.predict_proba(X_test)[:, 1]

# --------------------------------
# MODEL 2: RANDOM FOREST
# --------------------------------

print("\nTraining Random Forest...")

rf_model = RandomForestClassifier(
    n_estimators=150,
    max_depth=15,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)

rf_predictions = rf_model.predict(X_test)
rf_probabilities = rf_model.predict_proba(X_test)[:, 1]

# --------------------------------
# MODEL EVALUATION
# --------------------------------

def evaluate_model(name, y_true, predictions, probabilities):

    print("\n" + "=" * 45)
    print(name)
    print("=" * 45)

    print("Accuracy:", accuracy_score(y_true, predictions))
    print("Precision:", precision_score(y_true, predictions))
    print("Recall:", recall_score(y_true, predictions))
    print("F1 Score:", f1_score(y_true, predictions))

    print(
        "PR-AUC:",
        average_precision_score(y_true, probabilities)
    )

    print(
        "ROC-AUC:",
        roc_auc_score(y_true, probabilities)
    )

    print("\nClassification Report:")
    print(classification_report(y_true, predictions))

    print("Confusion Matrix:")
    print(confusion_matrix(y_true, predictions))


evaluate_model(
    "LOGISTIC REGRESSION",
    y_test,
    log_predictions,
    log_probabilities
)

evaluate_model(
    "RANDOM FOREST",
    y_test,
    rf_predictions,
    rf_probabilities
)

# --------------------------------
# SAVE TRAINED MODELS
# --------------------------------

joblib.dump(log_model, "models/logistic_model.pkl")
joblib.dump(rf_model, "models/random_forest_model.pkl")

print("\nBoth models saved successfully!")
