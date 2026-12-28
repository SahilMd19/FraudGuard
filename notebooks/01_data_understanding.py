
import pandas as pd
import numpy as np

# Load the dataset
data = pd.read_csv("dataset/creditcard.csv")

# 1. Display first 5 transactions
print("\nFIRST 5 TRANSACTIONS")
print(data.head())

# 2. Check dataset dimensions
print("\nDATASET SHAPE")
print("Rows:", data.shape[0])
print("Columns:", data.shape[1])

# 3. Check column information
print("\nDATASET INFORMATION")
print(data.info())

# 4. Check missing values
print("\nMISSING VALUES")
print(data.isnull().sum())

# 5. Check duplicate records
print("\nDUPLICATE RECORDS")
print(data.duplicated().sum())

# 6. Count genuine and fraudulent transactions
print("\nTRANSACTION CLASS DISTRIBUTION")
print(data["Class"].value_counts())

# 7. Calculate fraud percentage
fraud_percentage = (data["Class"].sum() / len(data)) * 100

print("\nFRAUD PERCENTAGE")
print(f"{fraud_percentage:.4f}%")

# 8. Transaction amount statistics
print("\nTRANSACTION AMOUNT STATISTICS")
print(data["Amount"].describe())
