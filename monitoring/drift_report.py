import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

# Load dataset
data = pd.read_csv("Data/diabetes.csv")

# Create reference and current datasets
reference_data = data.sample(frac=0.7, random_state=42).drop(columns=["Outcome"])
current_data = data.drop(reference_data.index).drop(columns=["Outcome"])

# Create data drift report
report = Report([
    DataDriftPreset()
])

# Run the report
result = report.run(
    current_data=current_data,
    reference_data=reference_data
)
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "Data" / "diabetes_health_indicators.csv"
REPORT_PATH = PROJECT_ROOT / "reports" / "data_drift_report_health_indicators.html"

data = pd.read_csv(DATA_PATH)

reference_data = (
    data.sample(frac=0.7, random_state=42)
    .drop(columns=["Diabetes_binary"])
)

current_data = (
    data.drop(reference_data.index)
    .drop(columns=["Diabetes_binary"])
)

report = Report([
    DataDriftPreset()
])

result = report.run(
    current_data=current_data,
    reference_data=reference_data
)

REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
result.save_html(str(REPORT_PATH))

print("Evidently AI data drift report generated successfully!")
print(f"Dataset rows: {len(data)}")
print(f"Reference rows: {len(reference_data)}")
print(f"Current rows: {len(current_data)}")
print(f"Report saved to: {REPORT_PATH}")


# Save the report
result.save_html("reports/data_drift_report.html")

print("Data drift report generated successfully!")