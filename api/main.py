
from pathlib import Path

import joblib
from fastapi import FastAPI, Request
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from fastapi.responses import HTMLResponse

app = FastAPI(title="Diabetes Prediction API")

# Resolve paths relative to the project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "diabetes_model.pkl"
TEMPLATES_PATH = PROJECT_ROOT / "templates"

# Load the trained model
model = joblib.load(MODEL_PATH)

# Configure HTML templates
templates = Jinja2Templates(directory=str(TEMPLATES_PATH))


class DiabetesData(BaseModel):
    Pregnancies: int
    Glucose: float
    BloodPressure: float
    SkinThickness: float
    Insulin: float
    BMI: float
    DiabetesPedigreeFunction: float
    Age: int


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={}
    )


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict")
def predict(data: DiabetesData):
    input_data = [[
        data.Pregnancies,
        data.Glucose,
        data.BloodPressure,
        data.SkinThickness,
        data.Insulin,
        data.BMI,
        data.DiabetesPedigreeFunction,
        data.Age
    ]]

    prediction = model.predict(input_data)

    return {"prediction": int(prediction[0])}
