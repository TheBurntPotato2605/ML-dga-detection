# DGA Detection Evaluation Report: RandomForest vs XGBoost

## Overall metrics (balanced test set)

| Metric | RandomForest | XGBoost |
|---|---|---|
| accuracy | 0.8665 | 0.8551 |
| precision | 0.9464 | 0.9371 |
| recall | 0.7769 | 0.7613 |
| f1 | 0.8533 | 0.8401 |
| fpr | 0.0440 | 0.0511 |

![Overall metrics comparison](chart_model_comparison_overall.png)

![Confusion Matrix RandomForest](chart_confusion_matrix_random_forest.png)

![Confusion Matrix XGBoost](chart_confusion_matrix_xgboost.png)

![Family distribution](chart_family_distribution.png)

## Detection rate comparison per family

![Per-family comparison](chart_model_comparison_by_family.png)

