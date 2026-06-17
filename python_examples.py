"""
sample_requests/python_examples.py
Demo Python requests for the Churn Prediction API.

Run the API first:
  docker-compose up --build   # via Docker
  uvicorn app.main:app --reload   # local dev
"""

import json
import urllib.request
import urllib.error

BASE = "http://localhost:8000"

HIGH_RISK_CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 1,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 2,
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 95.50,
    "TotalCharges": 191.0,
    "PhoneService": "Yes",
    "MultipleLines": "Yes",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
}

LOW_RISK_CUSTOMER = {
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "Yes",
    "tenure": 60,
    "Contract": "Two year",
    "PaperlessBilling": "No",
    "PaymentMethod": "Bank transfer",
    "MonthlyCharges": 55.00,
    "TotalCharges": 3300.0,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "Yes",
    "OnlineBackup": "Yes",
    "DeviceProtection": "Yes",
    "TechSupport": "Yes",
    "StreamingTV": "No",
    "StreamingMovies": "No",
}


def _post(endpoint: str, payload: dict) -> dict:
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        f"{BASE}{endpoint}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read())


def _get(endpoint: str) -> dict:
    with urllib.request.urlopen(f"{BASE}{endpoint}") as resp:
        return json.loads(resp.read())


if __name__ == "__main__":
    print("\n── 1. Health check ──────────────────────────────")
    print(json.dumps(_get("/health"), indent=2))

    print("\n── 2. High-risk customer ────────────────────────")
    result = _post("/predict", HIGH_RISK_CUSTOMER)
    print(json.dumps(result, indent=2))

    print("\n── 3. Low-risk customer ─────────────────────────")
    result = _post("/predict", LOW_RISK_CUSTOMER)
    print(json.dumps(result, indent=2))

    print("\n── 4. Batch prediction ──────────────────────────")
    result = _post("/predict/batch", {"customers": [HIGH_RISK_CUSTOMER, LOW_RISK_CUSTOMER]})
    print(json.dumps(result, indent=2))

    print("\n── 5. Feature list ──────────────────────────────")
    result = _get("/features")
    print(f"Total features: {result['feature_count']}")
    print("Features:", result["features"])
