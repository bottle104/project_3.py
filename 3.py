
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns 

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler

#* Read dataset
df = pd.read_csv("heart_failure_clinical_records_dataset.csv")

#* Basic exploration
print(df.head())
print(df.info())
print(df.describe())
print(df.isna().sum())
print("Duplicates:", df.duplicated().sum())

#* Separate features and target
#* DEATH_EVENT is the target (binary classification)
X = df.drop(columns=["DEATH_EVENT"])
y = df["DEATH_EVENT"]

#* Train-test split FIRST (to avoid data leakage)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, train_size=0.8, random_state=42, stratify=y
)

#* Create StandardScaler
scaler = StandardScaler()

#* Fit scaler ONLY on training data
X_train_scaled = scaler.fit_transform(X_train)

#* Transform test data using SAME scaler
X_test_scaled = scaler.transform(X_test)

#* Convert back to DataFrame (keeps column names)
X_train_scaled = pd.DataFrame(X_train_scaled, columns=X.columns)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=X.columns)

#* Create Logistic Regression model
model = LogisticRegression(max_iter=1000)

#* Train model
model.fit(X_train_scaled, y_train)

#* Predict on test data
y_pred = model.predict(X_test_scaled)

#* Evaluation metrics
acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("Accuracy:", acc)
print("Confusion Matrix:\n", cm)

#* Classification report (precision, recall, f1-score)
print(classification_report(y_test, y_pred))

#* Feature importance (coefficients)
coef_series = pd.Series(
    model.coef_.ravel(),
    index=X.columns
).sort_values(key=abs, ascending=False)

print(coef_series)

#* Plot feature importance
coef_series.plot(kind="bar", figsize=(10,6), title="Logistic Regression Coefficients")
plt.tight_layout()
plt.show()

#* Plot confusion matrix heatmap
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()
