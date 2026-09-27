from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI(title="Diabetes Prediction API")

# Load trained model
model = joblib.load("models/diabetes_model.pkl")


class DiabetesData(BaseModel):
    Pregnancies: int
    Glucose: float
    BloodPressure: float
    SkinThickness: float
    Insulin: float
    BMI: float
    DiabetesPedigreeFunction: float
    Age: int


@app.get("/")
def home():
    return {"message": "Diabetes Prediction API is running"}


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