# E-Commerce Purchase Intent Prediction with Explainable AI

An end-to-end machine-learning capstone that estimates whether an e-commerce browsing session will convert. It includes data validation, behavioural feature engineering, six-model comparison, a saved CatBoost pipeline, SHAP global explanation, FastAPI inference and a Streamlit dashboard.

## Results (reproducible held-out split)

| Metric | Result |
|---|---:|
| Sessions | 12,000 |
| Conversion prevalence | 15.72% |
| Selected model | CatBoost |
| Validation-selected threshold | 0.7323 |
| Test accuracy | 0.930 |
| Test purchase precision | 0.734 |
| Test purchase recall | 0.870 |
| Test purchase F1 | 0.796 |
| Test ROC-AUC | 0.973 |
| Test PR-AUC | 0.870 |

See `reports/model_comparison.csv`, `reports/cross_validation_pr_auc.csv` and `reports/metrics.json`. Metrics are from the supplied dataset and are not a guarantee of live performance.

## Repository layout

- `dataset/` — supplied session data and dictionary
- `notebooks/` — exploratory analysis
- `src/` — feature engineering, model adapter and API
- `dashboard/` — Streamlit application
- `models/` — fitted pipeline and threshold
- `reports/` — evaluation tables and SHAP plot
- `tests/` — smoke tests
- `docs/` — architecture, model card and challenge log
- `Dockerfile.*`, `docker-compose.yml` — local container configuration
- `.github/workflows/ci.yml` — test/lint workflow

## Run locally (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pytest -q
uvicorn src.api:app --reload
```

API: http://127.0.0.1:8000/health and interactive docs: http://127.0.0.1:8000/docs.

In a second terminal:

```powershell
streamlit run dashboard/app.py
```

Dashboard: http://localhost:8501.

## Docker

```bash
docker compose up --build
```

API: port 8000; dashboard: port 8501.

## API example

`POST /predict` with JSON fields matching the 17 input columns. Example payload:

```json
{
  "Administrative": 1, "Administrative_Duration": 14.6,
  "Informational": 0, "Informational_Duration": 0,
  "ProductRelated": 12, "ProductRelated_Duration": 340,
  "BounceRates": 0.02, "ExitRates": 0.04, "PageValues": 0,
  "SpecialDay": 0, "Month": "Nov", "OperatingSystems": 2,
  "Browser": 2, "Region": 1, "TrafficType": 2,
  "VisitorType": "Returning_Visitor", "Weekend": false
}
```

Response includes prediction, conversion probability, confidence, threshold and top global feature importance. These top features are global drivers, not per-session causal explanations.

## Methodology

CRISP-DM: business understanding → data understanding → data preparation → modelling → evaluation → deployment. Numeric fields use median imputation and RobustScaler; categorical fields (including integer-coded IDs) use most-frequent imputation and one-hot encoding. Feature engineering adds total pages, total duration, product-page share and average time measures. Six models are compared; the threshold is selected on a validation split by F1 and assessed on a held-out test split.

## Important caveats

- PageValues may only be known late in a visit; perform the documented ablation before claiming early-session predictions.
- The threshold is a validation-F1 operating point, not a profit-optimised threshold because intervention cost and conversion value were not supplied.
- LIME, MLflow model registry, live AWS deployment, and production monitoring are not implemented in this initial packaged version. See `docs/CHALLENGES.md` for the transparent scope ledger.
- Use anonymised data responsibly; do not use scores as the sole basis for consequential decisions.
