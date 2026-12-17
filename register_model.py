import mlflow

models = mlflow.search_registered_models()

for model in models:
    print("Model name:", model.name)
    for version in model.latest_versions:
        print("Version:", version.version)
        print("Status:", version.status)python check_model.py