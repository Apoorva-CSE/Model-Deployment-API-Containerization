"""
train_model.py
Trains a RandomForestClassifier on the Telco customer churn dataset,
applies SMOTE for class-balance / bias mitigation, then saves:
  - model.joblib          (fitted RandomForestClassifier)
  - feature_columns.joblib (ordered list of one-hot columns)
"""

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

# ── Load & preprocess ────────────────────────────────────────────────────────
data = pd.read_csv("customer_churn_data.csv")
X = data.drop(["Churn", "customerID"], axis=1)
y = data["Churn"]
X = pd.get_dummies(X, drop_first=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ── SMOTE (bias mitigation) ───────────────────────────────────────────────────
sm = SMOTE(random_state=42)
X_res, y_res = sm.fit_resample(X_train, y_train)

# ── Train ─────────────────────────────────────────────────────────────────────
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_res, y_res)

print(classification_report(y_test, model.predict(X_test)))

# ── Persist ───────────────────────────────────────────────────────────────────
joblib.dump(model, "app/model.joblib")
joblib.dump(list(X.columns), "app/feature_columns.joblib")
print("✅  Model and feature columns saved to app/")
