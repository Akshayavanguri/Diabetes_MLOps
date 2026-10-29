
from pathlib import Path
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

root = Path(__file__).resolve().parent.parent

df = pd.read_csv(
    root / "Data" / "diabetes_health_indicators.csv"
)

X = df.drop(columns=["Diabetes_binary"])
y = df["Diabetes_binary"].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

model = XGBClassifier()
model.load_model(
    str(root / "models" / "diabetes_xgboost.ubj")
)

probabilities = model.predict_proba(X_test)[:, 1]
predictions = (probabilities >= 0.66).astype(int)

print("Saved XGBoost model loaded successfully")
print("Test rows:", len(X_test))
print("Accuracy:", round(accuracy_score(y_test, predictions) * 100, 2), "%")
print("Precision:", round(precision_score(y_test, predictions, zero_division=0) * 100, 2), "%")
print("Recall:", round(recall_score(y_test, predictions, zero_division=0) * 100, 2), "%")
print("F1 Score:", round(f1_score(y_test, predictions, zero_division=0) * 100, 2), "%")
print("ROC-AUC:", round(roc_auc_score(y_test, probabilities), 4))
print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))
