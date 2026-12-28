# FraudGuard – Financial Fraud Detection System

FraudGuard is a machine learning-based financial transaction fraud detection system that evaluates transaction data and identifies potentially fraudulent activity.

The project combines machine learning, a FastAPI prediction backend, and an interactive Streamlit dashboard to provide transaction risk assessments and model insights.

## Key Features

- **Fraud Detection:** Predicts whether a transaction is legitimate or potentially fraudulent.
- **Risk Assessment:** Displays fraud probability and risk classification.
- **Model Comparison:** Compares Logistic Regression and Random Forest models.
- **Explainable Predictions:** Uses SHAP to show which features influence individual predictions.
- **Dataset Exploration:** Explore transaction distributions and class imbalance.
- **Prediction History:** View predictions made during the current dashboard session.

## Technology Stack

- **Programming:** Python
- **Machine Learning:** Scikit-learn, Imbalanced-learn
- **Data Analysis:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn, Plotly
- **Explainable AI:** SHAP
- **Backend API:** FastAPI
- **Dashboard:** Streamlit

## Dataset

The project uses the Credit Card Fraud Detection dataset from Kaggle, originally made available by the Machine Learning Group of ULB.

- Total transactions: 284,807
- Legitimate transactions: 284,315
- Fraudulent transactions: 492
- Fraud rate: Approximately 0.17%

The dataset contains anonymized PCA-transformed features (`V1`–`V28`), along with transaction time, amount, and class labels.

Dataset source: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

## Machine Learning Workflow

1. Data understanding and exploration
2. Exploratory data analysis and visualization
3. Train-test splitting with stratification
4. Feature scaling
5. Handling class imbalance using SMOTE on the training data
6. Model training and evaluation
7. Fraud prediction through the API
8. SHAP-based prediction explanations

## Model Performance

The Random Forest model was selected based on its overall performance on the imbalanced test dataset.

| Metric | Random Forest |
|---|---:|
| Accuracy | 99.89% |
| Precision | 64.34% |
| Recall | 84.69% |
| F1-score | 73.13% |
| PR-AUC | 83.20% |
| ROC-AUC | 98.47% |

The model detected 83 out of 98 fraudulent transactions in the test set, with 46 legitimate transactions incorrectly flagged.

These results are based on the selected test split and a classification threshold of 0.5. They do not represent guaranteed real-world performance.

## Project Structure

```text
FraudGuard/
├── app/
│   ├── dashboard.py
│   ├── dashboard_backup.py
│   └── main.py
├── dataset/
│   └── creditcard.csv
├── models/
│   ├── logistic_model.pkl
│   ├── random_forest_model.pkl
│   ├── scaler.pkl
│   └── processed_data.npz
├── notebooks/
│   ├── 01_data_understanding.py
│   ├── 02_data_visualization.py
│   ├── 03_data_preprocessing.py
│   └── 04_model_training.py
├── src/
│   ├── explain.py
│   └── predict.py
├── requirements.txt
└── README.md
```

## Installation

1. Clone the repository.
2. Navigate to the project directory.
3. Create and activate a Python virtual environment.
4. Install the required packages:

```bash
pip install -r requirements.txt
```

5. Download the Credit Card Fraud Detection dataset from the source above and place `creditcard.csv` inside the `dataset/` directory.

## Running the Application

Start the FastAPI backend:

```bash
python -m uvicorn app.main:app --reload
```

In a separate terminal, activate the same virtual environment and start the dashboard:

```bash
python -m streamlit run app/dashboard.py
```

The dashboard and API run locally on your computer.

## Project Scope

FraudGuard is an educational machine learning project built to demonstrate an end-to-end fraud detection workflow. It is not a production banking or payment security system.