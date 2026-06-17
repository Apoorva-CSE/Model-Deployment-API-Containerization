#!/usr/bin/env bash
# ============================================================
#  sample_requests/curl_examples.sh
#  Demo curl commands for the Churn Prediction API
#  Start the server first:
#    docker-compose up --build   (Docker)
#    uvicorn app.main:app --reload  (local dev)
# ============================================================

BASE="http://localhost:8000"

echo ""
echo "══════════════════════════════════════════════════"
echo " 1. Health check"
echo "══════════════════════════════════════════════════"
curl -s "$BASE/health" | python3 -m json.tool

echo ""
echo "══════════════════════════════════════════════════"
echo " 2. Single prediction – HIGH RISK customer"
echo "══════════════════════════════════════════════════"
curl -s -X POST "$BASE/predict" \
  -H "Content-Type: application/json" \
  -d '{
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
    "StreamingMovies": "Yes"
  }' | python3 -m json.tool

echo ""
echo "══════════════════════════════════════════════════"
echo " 3. Single prediction – LOW RISK customer"
echo "══════════════════════════════════════════════════"
curl -s -X POST "$BASE/predict" \
  -H "Content-Type: application/json" \
  -d '{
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
    "StreamingMovies": "No"
  }' | python3 -m json.tool

echo ""
echo "══════════════════════════════════════════════════"
echo " 4. Batch prediction (2 customers)"
echo "══════════════════════════════════════════════════"
curl -s -X POST "$BASE/predict/batch" \
  -H "Content-Type: application/json" \
  -d '{
    "customers": [
      {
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
        "StreamingMovies": "Yes"
      },
      {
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
        "StreamingMovies": "No"
      }
    ]
  }' | python3 -m json.tool

echo ""
echo "══════════════════════════════════════════════════"
echo " 5. List model features"
echo "══════════════════════════════════════════════════"
curl -s "$BASE/features" | python3 -m json.tool
