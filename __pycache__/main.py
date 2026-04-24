from fastapi import FastAPI, HTTPException
from pydantic import BaseModel 
import joblib 
import numpy as np 
import os 

app = FastAPI()

MODEL_PATH = "model.joblib"
CLASSES = {0: "malignant", 1: "benign"}

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file '{MODEL_PATH}' not found. Please train the model first.")

model = joblib.load(MODEL_PATH)

class PredictionRequest(BaseModel):
    features: list[float]

@app.get("/")
def root():
    return {"message": "API is running"}

@app.post("/predict")
def predict(request: PredictionRequest):
    try: 
        if len(request.features) != 30:
            raise ValueError("You must send exactly 30 features!")
        
        X = np.array([request.features])

        pred = int(model.predict(X)[0])
        probs = model.predict_proba(X)[0]

        return {
            "prediction": CLASSES[pred], 
            "probabilities": {
                CLASSES[i]: float(probs[i]) for i in range(len(probs))
            }
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))