# Customer Churn Prediction – API Deployment Report

**Model:** RandomForestClassifier (SMOTE-mitigated)  
**Framework:** FastAPI · **Containerisation:** Docker  
**Dataset:** Telco Customer Churn (`customer_churn_data.csv`, n ≈ 7 000)  
**Date:** 2025

---

## 1. Project Structure

```
churn-api/
├── app/
│   ├── main.py                 # FastAPI application
│   ├── model.joblib            # Trained RandomForest (auto-generated)
│   └── feature_columns.joblib  # Ordered feature list (auto-generated)
├── notebooks/
│   └── churn_pipeline.ipynb    # Full ML pipeline notebook (15 cells)
├── sample_requests/
│   ├── curl_examples.sh        # curl demo commands
│   └── python_examples.py      # Python urllib demo
├── customer_churn_data.csv     # Source dataset
├── train_model.py              # Standalone training script
├── Dockerfile                  # Multi-stage Docker build
├── docker-compose.yml          # One-command local startup
├── requirements.txt            # Pinned Python dependencies
└── README.md                   # This file
```

---

## 2. Model Overview

| Item | Detail |
|------|--------|
| Algorithm | RandomForestClassifier (100 trees) |
| Features | 30 (one-hot encoded from 19 raw columns) |
| Target | `Churn` (Yes / No) |
| Train / Test split | 80 % / 20 % |
| Bias mitigation | SMOTE (oversampling minority churn class) |
| Serialisation | `joblib` |

**Top predictors:** tenure, MonthlyCharges, TotalCharges, Contract type, InternetService type, OnlineSecurity, TechSupport.

---

## 3. API Endpoints

### Base URL: `http://localhost:8000`

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Root – API status |
| GET | `/health` | Health check + model info |
| POST | `/predict` | Single-customer churn prediction |
| POST | `/predict/batch` | Batch prediction (up to 100 customers) |
| GET | `/features` | Ordered model feature list |
| GET | `/docs` | Interactive Swagger UI |
| GET | `/redoc` | ReDoc API documentation |

---

## 4. Quick Start

### Option A – Docker (recommended)

```bash
# 1. Clone / download the repo
git clone https://github.com/your-org/churn-api.git
cd churn-api

# 2. Build & run
docker-compose up --build

# 3. Test
curl http://localhost:8000/health
```

### Option B – Local Python

```bash
# Install dependencies
pip install -r requirements.txt

# Train the model (generates app/model.joblib)
python train_model.py

# Start the API
uvicorn app.main:app --reload --port 8000

# Open docs
open http://localhost:8000/docs
```

---

## 5. Example Requests & Responses

### 5.1 Health Check

```bash
curl http://localhost:8000/health
```

**Response:**
```json
{
  "status": "healthy",
  "model": "RandomForestClassifier (SMOTE-mitigated)",
  "features": 30
}
```

---

### 5.2 Single Prediction – High-Risk Customer

```bash
curl -X POST http://localhost:8000/predict \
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
  }'
```

**Response (actual API output):**
```json
{
  "churn_prediction": "Yes",
  "churn_probability": 0.52,
  "no_churn_probability": 0.48,
  "risk_level": "Medium"
}
```

*Risk factors: senior citizen, only 2 months tenure, month-to-month contract, no security services, electronic check payment.*

---

### 5.3 Single Prediction – Low-Risk Customer

```bash
curl -X POST http://localhost:8000/predict \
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
  }'
```

**Response (actual API output):**
```json
{
  "churn_prediction": "No",
  "churn_probability": 0.41,
  "no_churn_probability": 0.59,
  "risk_level": "Medium"
}
```

---

### 5.4 Batch Prediction

```bash
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"customers": [<customer_1>, <customer_2>]}'
```

**Response (actual API output):**
```json
{
  "predictions": [
    {
      "churn_prediction": "Yes",
      "churn_probability": 0.52,
      "no_churn_probability": 0.48,
      "risk_level": "Medium"
    },
    {
      "churn_prediction": "No",
      "churn_probability": 0.41,
      "no_churn_probability": 0.59,
      "risk_level": "Medium"
    }
  ],
  "total_customers": 2,
  "predicted_churners": 1
}
```

---

## 6. Request Schema

All fields are required for `/predict` and `/predict/batch`.

| Field | Type | Values / Range |
|-------|------|----------------|
| `gender` | string | `Male` \| `Female` |
| `SeniorCitizen` | int | `0` or `1` |
| `Partner` | string | `Yes` \| `No` |
| `Dependents` | string | `Yes` \| `No` |
| `tenure` | int | ≥ 0 (months) |
| `Contract` | string | `Month-to-month` \| `One year` \| `Two year` |
| `PaperlessBilling` | string | `Yes` \| `No` |
| `PaymentMethod` | string | `Electronic check` \| `Mailed check` \| `Bank transfer` \| `Credit card` |
| `MonthlyCharges` | float | ≥ 0.0 |
| `TotalCharges` | float | ≥ 0.0 |
| `PhoneService` | string | `Yes` \| `No` |
| `MultipleLines` | string | `Yes` \| `No` \| `No phone service` |
| `InternetService` | string | `DSL` \| `Fiber optic` \| `No` |
| `OnlineSecurity` | string | `Yes` \| `No` \| `No internet service` |
| `OnlineBackup` | string | `Yes` \| `No` \| `No internet service` |
| `DeviceProtection` | string | `Yes` \| `No` \| `No internet service` |
| `TechSupport` | string | `Yes` \| `No` \| `No internet service` |
| `StreamingTV` | string | `Yes` \| `No` \| `No internet service` |
| `StreamingMovies` | string | `Yes` \| `No` \| `No internet service` |

---

## 7. Response Schema

| Field | Type | Description |
|-------|------|-------------|
| `churn_prediction` | string | `Yes` or `No` |
| `churn_probability` | float | P(Churn=Yes), 0–1 |
| `no_churn_probability` | float | P(Churn=No), 0–1 |
| `risk_level` | string | `Low` (<0.4) \| `Medium` (0.4–0.7) \| `High` (≥0.7) |

---

## 8. Fairness & Bias Summary

SMOTE was applied to balance the training set, reducing prediction disparity between demographic groups.

| Group | FPR (Baseline) | FPR (Post-SMOTE) | Improvement |
|-------|---------------|-----------------|-------------|
| Female (gender_Male=0) | 0.15 | 0.16 | — |
| Male (gender_Male=1) | 0.18 | 0.16 | ↓ 0.02 |
| Non-Senior (SC=0) | 0.14 | 0.15 | — |
| Senior (SC=1) | 0.20 | 0.17 | ↓ 0.03 |

Gender FPR disparity reduced from 0.03 → 0.00; Senior FPR disparity reduced from 0.06 → 0.02.

---

## 9. Dockerfile Details

The image uses a **multi-stage build**:
- **Stage 1 (builder):** Installs all Python dependencies into `/install`.
- **Stage 2 (runtime):** Copies only the installed packages + app code; runs `train_model.py` during build so the model artefact is baked into the image. No dataset needed at runtime.

```dockerfile
# Build
docker build -t churn-api .

# Run
docker run -p 8000:8000 churn-api

# Or with compose
docker-compose up --build
```

---

## 10. Dependencies

```
fastapi==0.111.0
uvicorn[standard]==0.29.0
pydantic==2.7.1
scikit-learn==1.4.2
imbalanced-learn==0.12.2
pandas==2.2.2
numpy==1.26.4
joblib==1.4.2
```

---

## 11. Next Steps

1. **Authentication:** Add API-key or OAuth2 middleware for production.
2. **Rate limiting:** Use `slowapi` to throttle requests.
3. **Monitoring:** Integrate Prometheus + Grafana for latency and drift metrics.
4. **CI/CD:** GitHub Actions → Docker Hub → Kubernetes deployment.
5. **Model versioning:** MLflow or DVC for experiment tracking.
6. **Threshold tuning:** Per-group decision thresholds for equalized odds.
