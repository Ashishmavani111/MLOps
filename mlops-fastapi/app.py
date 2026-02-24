from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import joblib

app = FastAPI(
  title="ML Model Deployment API",
  description="MLOps Demo using FastAPI",
  version="1.0"
)

# Load trained model
model = joblib.load("model.pkl")

class PredictionInput(BaseModel):
  features: List[float]

@app.get("/")
def home():
  return{"message": "ML Model API is  running"}

@app.post("/predict")
def predict(input_data: PredictionInput):
  prediction = model.predict([input_data.features])
  return {"prediction": int(prediction[0])}