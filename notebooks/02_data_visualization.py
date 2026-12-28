
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
data = pd.read_csv("dataset/creditcard.csv")

sns.set_style("whitegrid")

# 1. Genuine vs Fraud transactions
plt.figure(figsize=(8, 5))
sns.countplot(x="Class", data=data)
plt.title("Genuine vs Fraud Transactions")
plt.xticks([0, 1], ["Genuine", "Fraud"])
plt.xlabel("Transaction Type")
plt.ylabel("Number of Transactions")
plt.show()

# 2. Transaction amount distribution
plt.figure(figsize=(8, 5))
sns.histplot(data["Amount"], bins=50, kde=True)
plt.title("Transaction Amount Distribution")
plt.xlabel("Transaction Amount")
plt.show()

# 3. Compare transaction amounts
plt.figure(figsize=(8, 5))
sns.boxplot(x="Class", y="Amount", data=data)
plt.title("Transaction Amount: Genuine vs Fraud")
plt.xticks([0, 1], ["Genuine", "Fraud"])
plt.show()

# 4. Fraud percentage
fraud_rate = data["Class"].value_counts(normalize=True) * 100
print("Transaction distribution (%):")
print(fraud_rate)

# 5. Average transaction amount
print("\nAverage transaction amount:")
print(data.groupby("Class")["Amount"].mean())
