import json, joblib, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             classification_report, confusion_matrix)
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

df = pd.read_csv("german_credit.csv")
y = 1 - df.pop("credit_risk")          # 1 = bad credit (the risk we predict)
# Sensitive attributes are not used as inputs
X = df.drop(columns=["personal_status_sex", "foreign_worker", "age"])

num = X.select_dtypes("number").columns.tolist()
cat = [c for c in X.columns if c not in num]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

def pipe(model):
    prep = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat)], sparse_threshold=0)
    return Pipeline([("prep", prep), ("model", model)])

models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                            class_weight="balanced", random_state=42),
    "Gradient Boosting": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05,
                                                        random_state=42),
}
# Model is chosen by cross-validation on training data only
cv = {n: cross_val_score(pipe(m), Xtr, ytr, cv=5, scoring="roc_auc").mean()
      for n, m in models.items()}
for n, s in cv.items():
    print(f"{n:22s} CV ROC-AUC = {s:.3f}")
best = max(cv, key=cv.get)
model = pipe(models[best]).fit(Xtr, ytr)

proba = model.predict_proba(Xte)[:, 1]
pred = (proba >= 0.5).astype(int)
print("\nSelected:", best)
print("Test ROC-AUC:", round(roc_auc_score(yte, proba), 3))
print("Test PR-AUC :", round(average_precision_score(yte, proba), 3))
print(confusion_matrix(yte, pred))
print(classification_report(yte, pred, target_names=["good", "bad"]))

imp = permutation_importance(model, Xte, yte, scoring="roc_auc", n_repeats=10, random_state=42)
top = pd.Series(imp.importances_mean, index=X.columns).nlargest(8)
print("Top features:\n", top.round(3).to_string())

joblib.dump({"model": model, "sample": X}, "model.joblib")
