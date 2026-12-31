# Disease Prediction

Predicts diabetes (Pima Indians) and breast cancer (UCI Wisconsin) with Logistic Regression, SVM, Random Forest and XGBoost. Impossible zero values in the diabetes data are treated as missing. For learning only, not for diagnosis.

## Run

```
pip install -r requirements.txt
python main.py
```

## Results

| dataset | model | cv_roc_auc | accuracy | precision | recall | f1 | roc_auc |
|---|---|---|---|---|---|---|---|
| diabetes | Logistic Regression | 0.843 | 0.708 | 0.6 | 0.5 | 0.545 | 0.813 |
| diabetes | SVM | 0.826 | 0.74 | 0.652 | 0.556 | 0.6 | 0.796 |
| diabetes | Random Forest | 0.821 | 0.74 | 0.659 | 0.537 | 0.592 | 0.816 |
| diabetes | XGBoost | 0.826 | 0.753 | 0.674 | 0.574 | 0.62 | 0.825 |
| breast_cancer | Logistic Regression | 0.995 | 0.965 | 0.975 | 0.929 | 0.951 | 0.996 |
| breast_cancer | SVM | 0.994 | 0.974 | 1.0 | 0.929 | 0.963 | 0.995 |
| breast_cancer | Random Forest | 0.99 | 0.974 | 1.0 | 0.929 | 0.963 | 0.994 |
| breast_cancer | XGBoost | 0.991 | 0.965 | 1.0 | 0.905 | 0.95 | 0.995 |

Limitation: diabetes recall is low at the default 0.5 threshold, so many positive cases are missed.
