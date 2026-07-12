# DGA Detection Evaluation Report: RandomForest vs XGBoost

## Overall metrics (balanced test set)

| Metric | RandomForest | XGBoost |
|---|---|---|
| accuracy | 0.8425 | 0.8368 |
| precision | 0.9465 | 0.9401 |
| recall | 0.7259 | 0.7195 |
| f1 | 0.8217 | 0.8151 |
| fpr | 0.0410 | 0.0459 |

![Overall metrics comparison](chart_model_comparison_overall.png)

![Confusion Matrix RandomForest](chart_confusion_matrix_random_forest.png)

![Confusion Matrix XGBoost](chart_confusion_matrix_xgboost.png)

![Family distribution](chart_family_distribution.png)

## Detection rate comparison per family

![Per-family comparison](chart_model_comparison_by_family.png)

