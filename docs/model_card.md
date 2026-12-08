# Purchase-Intent Model Card

## Intended use

The model estimates whether an anonymous shopping session is likely to end in a purchase.
It is intended for analyst review and intervention planning such as discounts or free-shipping
banners. It must not be used to identify or profile a person.

## Training data

- 12,000 anonymised shopping sessions
- 17 raw session features plus `Converted`
- Positive conversion rate: approximately 15.7%
- Stratified 80/20 train/test split with seed 42

## Selected model

The Week 2 model comparison is recorded in `models/model_comparison.json`. The selected artifact
is `models/best_model.joblib`. It includes the fitted feature engineering and preprocessing steps.
At the documented default business assumptions, the operating threshold is value-based rather than
0.5.

## Performance

Lead metrics are PR-AUC and recall for the buying class. Accuracy is reported for completeness
only. The latest locally verified three-model run selected Logistic Regression:

- PR-AUC: 0.8414
- Recall: 96.82%
- Precision: 54.72%
- F1: 0.6992
- ROC-AUC: 0.9703

## PageValues caveat

`PageValues` is a strong predictive feature but may become known late in a session. It must not be
treated as available at an earlier real-time scoring point without a documented deployment
assumption. `use_page_values` in `config.yaml` disables this feature for an honest ablation.

## Explainability

The `XAIEngine` caches one SHAP explainer and one LIME explainer for repeated serving calls.
SHAP provides global and local views; LIME provides an independent local view. Native explainers
fall back to transparent coefficient/importances where an optional package is unavailable.

## Limitations

- The source data is historical and may not represent current traffic.
- Int-coded environment and traffic fields are categories, not ordinal quantities.
- Unknown categories are accepted using `handle_unknown="ignore"`.
- Predictions describe session likelihood, not guaranteed purchasing behaviour or causal effects.
- Operational thresholds should be recalibrated when conversion value or intervention cost changes.
- The model should be monitored for drift before real deployment.
