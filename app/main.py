from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
import os

app = FastAPI()

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")

# Load the model if it exists
try:
    model = joblib.load(MODEL_PATH)
except FileNotFoundError:
    model = None

class WineData(BaseModel):
    alcohol: float
    sulphates: float
    citric_acid: float
    volatile_acidity: float
    density: float

@app.post("/predict")
def predict(data: WineData):
    if model is None:
        return {"error": "Model not found."}
    
    # Create a dictionary with expected feature names
    input_data = {
        "alcohol": data.alcohol,
        "sulphates": data.sulphates,
        "citric acid": data.citric_acid,
        "volatile acidity": data.volatile_acidity,
        "density": data.density
    }
    
    # Define exact feature order required by the model
    feature_order = [
        "alcohol",
        "sulphates",
        "citric acid",
        "volatile acidity",
        "density"
    ]
    
    # Create the DataFrame
    df = pd.DataFrame([input_data], columns=feature_order)
    
    # Make prediction
    prediction = model.predict(df)[0]
    
    return {
        "name": "Mode Ruthwik",
        "roll_no": "2022BCS0135",
        "wine_quality": float(prediction)
    }
