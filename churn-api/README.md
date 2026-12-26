# Churn prediction API

A FastAPI service that returns a customer's churn probability from an XGBoost pipeline.

## Architecture
    IBM Telco sample data
      -> notebooks/model_comparison.ipynb  (split, preprocessing, tuning, selection)
      -> model/                             (preprocessor, XGBoost JSON, threshold)
      -> app/main.py                       (FastAPI: load once, validate, predict)
      -> Docker container on port 8000

`scripts/export_model.py` splits the notebook's saved pipeline into these files. The API rejoins them, so training and serving apply the same steps.

## Model
XGBoost, selected by cross-validated ROC-AUC (0.850). Test ROC-AUC 0.846.
At threshold 0.344: precision 0.564, recall 0.733.

## Run locally (Python 3.13)
    pip install -r requirements-dev.txt
    uvicorn app.main:app --reload
Interactive API docs: http://127.0.0.1:8000/docs

## API key
`/predict` requires the `X-API-Key` header. Set the key in the `API_KEY` environment variable before starting the server. Never commit it.

    export API_KEY="your-secret-key"      # Mac or Linux
    $env:API_KEY="your-secret-key"        # Windows PowerShell

In `/docs`, click **Authorize** and enter the key. `/health` needs no key.

## Run with Docker
    docker build -t churn-api .
    docker run -p 8000:8000 -e API_KEY="your-secret-key" churn-api

## Endpoints
| Method | Path | Purpose |
| --- | --- | --- |
| GET | /health | Returns `{"status": "ok"}` |
| POST | /predict | Returns a churn prediction |

### Request
All fields are required except `TotalCharges`, which may be null. Unknown fields are rejected.

| Field | Allowed values |
| --- | --- |
| gender | Female, Male |
| SeniorCitizen | 0, 1 |
| Partner, Dependents, PhoneService, PaperlessBilling | Yes, No |
| tenure | integer months, 0 to 120 |
| MultipleLines | Yes, No, No phone service |
| InternetService | DSL, Fiber optic, No |
| OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies | Yes, No, No internet service |
| Contract | Month-to-month, One year, Two year |
| PaymentMethod | Bank transfer (automatic), Credit card (automatic), Electronic check, Mailed check |
| MonthlyCharges | 0 to 1000 |
| TotalCharges | 0 to 100000, or null |

### Example
    curl -X POST http://127.0.0.1:8000/predict -H "X-API-Key: your-secret-key" -H "Content-Type: application/json" -d '{"gender":"Female","SeniorCitizen":0,"Partner":"No","Dependents":"No","tenure":2,"PhoneService":"Yes","MultipleLines":"No","InternetService":"Fiber optic","OnlineSecurity":"No","OnlineBackup":"No","DeviceProtection":"No","TechSupport":"No","StreamingTV":"No","StreamingMovies":"No","Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Electronic check","MonthlyCharges":70.7,"TotalCharges":151.65}'

Response (probability rounded here):

    {"churn_probability": 0.651, "will_churn": true, "threshold": 0.3444904386997223, "model_name": "XGBoost"}

Status codes: 200 for success, 401 for a missing or wrong key, 422 for invalid input, 503 if the server has no key set.

## Tests
    pytest

## Limitations
- Trained on sample data; not validated on real customers.
- Uses one shared API key. No rate limiting or drift monitoring. Add these before public use.
- Load only trusted model files.
