import pandas as pd
import mlflow
mlflow.set_experiment("Diabetes_Prediction")
# Load the diabetes dataset
data = pd.read_csv("data/diabetes.csv")

print("Dataset loaded successfully!")
print("Shape:", data.shape)
print("\nFirst 5 rows:")
print(data.head())
# Separate input features and target
X = data.drop("Outcome", axis=1)
y = data["Outcome"]

print("\nInput features shape:", X.shape)
print("Target shape:", y.shape)
from sklearn.model_selection import train_test_split

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)
from sklearn.linear_model import LogisticRegression

# Create the model
model = LogisticRegression(max_iter=1000)

# Train the model
mlflow.start_run()
model.fit(X_train, y_train)
print("\nModel trained successfully!")
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Make predictions
y_pred = model.predict(X_test)

# Calculate evaluation metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\nAccuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1-Score:", f1)
# Log metrics to MLflow
mlflow.log_metric("accuracy", accuracy)
mlflow.log_metric("precision", precision)
mlflow.log_metric("recall", recall)
mlflow.log_metric("f1_score", f1)
# Show sample predictions
print("\nSample Predictions:")

for i in range(5):
    print("Actual:", y_test.iloc[i], "Predicted:", y_pred[i])
import joblib

# Save the trained model
joblib.dump(model, "models/diabetes_model.pkl")

print("\nModel saved successfully!")
# Log the model to MLflow
mlflow.sklearn.log_model(model, "diabetes_model")
mlflow.end_run()