
import os
from pathlib import Path

import mlflow
import mlflow.xgboost
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "Data" / "diabetes_health_indicators.csv"
REPORT_PATH = PROJECT_ROOT / "reports" / "xgboost_tuning_results.csv"
THRESHOLD_REPORT_PATH = PROJECT_ROOT / "reports" / "threshold_comparison.csv"
MLFLOW_DB_PATH = PROJECT_ROOT / "mlflow.db"

os.makedirs(PROJECT_ROOT / "reports", exist_ok=True)

mlflow.set_tracking_uri(
    f"sqlite:///{MLFLOW_DB_PATH.as_posix()}"
)

mlflow.set_experiment("Diabetes_Health_Indicators_XGBoost")

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["Diabetes_binary"])
y = df["Diabetes_binary"].astype(int)

if not set(y.unique()).issubset({0, 1}):
    raise ValueError("Target must contain only 0 and 1.")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_train_fit, X_valid, y_train_fit, y_valid = train_test_split(
    X_train,
    y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)

negative_count = int((y_train_fit == 0).sum())
positive_count = int((y_train_fit == 1).sum())
scale_weight = negative_count / positive_count

print("Dataset:", DATA_PATH.name)
print("Dataset shape:", df.shape)
print("Training rows:", len(X_train_fit))
print("Validation rows:", len(X_valid))
print("Test rows:", len(X_test))
print("Positive-class weight:", round(scale_weight, 2))

model_parameters = {
    "n_estimators": 400,
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 3,
    "reg_lambda": 2,
    "scale_pos_weight": scale_weight,
    "eval_metric": "logloss",
    "random_state": 42,
    "n_jobs": -1
}

model = XGBClassifier(**model_parameters)

print("\nTraining XGBoost...")
model.fit(X_train_fit, y_train_fit)

valid_probabilities = model.predict_proba(X_valid)[:, 1]

threshold_results = []

print("\n--- Validation Threshold Comparison ---")

for threshold in [0.30, 0.40, 0.50, 0.60, 0.66]:
    valid_predictions = (
        valid_probabilities >= threshold
    ).astype(int)

    accuracy = accuracy_score(y_valid, valid_predictions)
    precision = precision_score(
        y_valid, valid_predictions, zero_division=0
    )
    recall = recall_score(
        y_valid, valid_predictions, zero_division=0
    )
    f1 = f1_score(
        y_valid, valid_predictions, zero_division=0
    )

    threshold_results.append({
        "Threshold": threshold,
        "Accuracy (%)": round(accuracy * 100, 2),
        "Precision (%)": round(precision * 100, 2),
        "Recall (%)": round(recall * 100, 2),
        "F1 (%)": round(f1 * 100, 2)
    })

threshold_df = pd.DataFrame(threshold_results)
print(threshold_df.to_string(index=False))

threshold_df.to_csv(THRESHOLD_REPORT_PATH, index=False)

best_row = threshold_df.loc[
    threshold_df["F1 (%)"].idxmax()
]

best_threshold = float(best_row["Threshold"])

print("\nSelected threshold:", best_threshold)
print("Best validation F1 (%):", best_row["F1 (%)"])

test_probabilities = model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

test_accuracy = accuracy_score(y_test, test_predictions)
test_precision = precision_score(
    y_test, test_predictions, zero_division=0
)
test_recall = recall_score(
    y_test, test_predictions, zero_division=0
)
test_f1 = f1_score(
    y_test, test_predictions, zero_division=0
)
test_roc_auc = roc_auc_score(y_test, test_probabilities)

print("\n--- Final Test Results ---")
print("Selected threshold:", best_threshold)
print("Accuracy:", round(test_accuracy * 100, 2), "%")
print("Precision:", round(test_precision * 100, 2), "%")
print("Recall:", round(test_recall * 100, 2), "%")
print("F1 Score:", round(test_f1 * 100, 2), "%")
print("ROC-AUC:", round(test_roc_auc, 4))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        test_predictions,
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, test_predictions))

results = pd.DataFrame([{
    "Model": "XGBoost with class weighting",
    "Dataset": DATA_PATH.name,
    "Threshold": best_threshold,
    "Accuracy (%)": round(test_accuracy * 100, 2),
    "Precision (%)": round(test_precision * 100, 2),
    "Recall (%)": round(test_recall * 100, 2),
    "F1 (%)": round(test_f1 * 100, 2),
    "ROC-AUC": round(test_roc_auc, 4)
}])

results.to_csv(REPORT_PATH, index=False)

print("\nResults saved to:", REPORT_PATH)
print("Threshold comparison saved to:", THRESHOLD_REPORT_PATH)

with mlflow.start_run(run_name="xgboost_health_indicators"):

    mlflow.set_tags({
        "dataset": DATA_PATH.name,
        "model": "XGBoost",
        "target": "Diabetes_binary",
        "purpose": "threshold_tuning_and_evaluation"
    })

    mlflow.log_param("dataset_name", DATA_PATH.name)
    mlflow.log_param("dataset_rows", len(df))
    mlflow.log_param("dataset_features", X.shape[1])
    mlflow.log_param("train_rows", len(X_train_fit))
    mlflow.log_param("validation_rows", len(X_valid))
    mlflow.log_param("test_rows", len(X_test))
    mlflow.log_param("selected_threshold", best_threshold)

    mlflow.log_params({
        key: value
        for key, value in model_parameters.items()
        if key != "n_jobs"
    })

    mlflow.log_metrics({
        "test_accuracy": test_accuracy,
        "test_precision": test_precision,
        "test_recall": test_recall,
        "test_f1": test_f1,
        "test_roc_auc": test_roc_auc,
        "validation_best_f1": float(best_row["F1 (%)"]) / 100
    })

    mlflow.log_artifact(str(REPORT_PATH))
    mlflow.log_artifact(str(THRESHOLD_REPORT_PATH))

    mlflow.xgboost.log_model(
        model,
        name="xgboost_health_indicators_model",
        input_example=X_train_fit.head(3)
    )

    print("\nMLflow run ID:", mlflow.active_run().info.run_id)
    print("MLflow experiment:", "Diabetes_Health_Indicators_XGBoost")
    print("Model and reports logged successfully.")

print("\nExperiment completed successfully.")
