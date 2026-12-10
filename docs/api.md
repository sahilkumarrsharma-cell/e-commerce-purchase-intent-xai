# API guide

The FastAPI application exposes:

- `GET /health` — readiness status (the saved model must load for startup to succeed).
- `POST /predict` — validated session data, purchase probability, threshold decision, confidence,
  SHAP contributions, and LIME or fallback contributions.
- `/docs` — interactive OpenAPI documentation.

The request schema is generated from `src/config/config.yaml`. It requires all configured raw
features; engineered features are created by the saved pipeline. Integer-coded OS, browser, region,
and traffic IDs are accepted as integer categories. Unknown values are supported by the fitted
one-hot encoder.

Example request (include every configured raw feature):

```json
{
  "Administrative": 1,
  "Administrative_Duration": 14.65,
  "Informational": 0,
  "Informational_Duration": 0.0,
  "ProductRelated": 12,
  "ProductRelated_Duration": 504.2,
  "BounceRates": 0.01,
  "ExitRates": 0.02,
  "PageValues": 0.0,
  "SpecialDay": 0.0,
  "Month": "Nov",
  "OperatingSystems": 1,
  "Browser": 2,
  "Region": 1,
  "TrafficType": 1,
  "VisitorType": "Returning_Visitor",
  "Weekend": 0
}
```

Run locally with `uvicorn src.api.app:app --reload`; open <http://127.0.0.1:8000/docs>.
Missing or invalid fields return HTTP 422.
Each response includes an `X-Request-ID` header. The API logs that ID, route, status, and
duration as JSON for request tracing; it does not log the submitted session values.
