"""Diabetes (Pima) and breast cancer (UCI Wisconsin) prediction with four classifiers."""
import joblib, pandas as pd, numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"

def diabetes():
    cols = ["pregnancies","glucose","blood_pressure","skin_thickness","insulin","bmi","pedigree","age","outcome"]
    df = pd.read_csv(URL, names=cols)
    y = df.pop("outcome")
    zero_is_missing = cols[1:6]
    df[zero_is_missing] = df[zero_is_missing].replace(0, np.nan)
    return df, y

def cancer():
    d = load_breast_cancer(as_frame=True)
    return d.data, 1 - d.target   # 1 = malignant

rows = []
for dname, load in [("diabetes", diabetes), ("breast_cancer", cancer)]:
    X, y = load()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "SVM": SVC(probability=True, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42),
        "XGBoost": XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, random_state=42),
    }
    best_cv = 0
    for name, m in models.items():
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), m)
        cv = cross_val_score(pipe, Xtr, ytr, cv=5, scoring="roc_auc").mean()
        pipe.fit(Xtr, ytr)
        p, pr = pipe.predict(Xte), pipe.predict_proba(Xte)[:, 1]
        rows.append(dict(dataset=dname, model=name, cv_roc_auc=cv, accuracy=accuracy_score(yte, p),
                         precision=precision_score(yte, p), recall=recall_score(yte, p),
                         f1=f1_score(yte, p), roc_auc=roc_auc_score(yte, pr)))
        if cv > best_cv:
            best_cv = cv
            joblib.dump(pipe, f"{dname}_model.joblib")
res = pd.DataFrame(rows).round(3)
res.to_csv("results.csv", index=False)
print(res.to_string(index=False))
