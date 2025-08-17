# model.py
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load data
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

# Split into features and target
X_train = train.drop(columns=["y"])
y_train = train["y"]

X_test = test.drop(columns=["id"])  # assuming test has 'id' column

# Train logistic regression
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Create submission file
submission = pd.DataFrame({
    "Id": test["id"],
    "y": y_pred
})
submission.to_csv("submission.csv", index=False)

print("✅ Training complete. Predictions saved to submission.csv")
