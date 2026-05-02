from fastapi import FastAPI, HTTPException
from pydantic import BaseModel 
import joblib 
import numpy as np 
import os 
import sqlite3 
from typing import List 

app = FastAPI()

MODEL_PATH = "model.joblib"
DB_PATH = "predictions.db"
CLASSES = {0: "malignant", 1: "benign"}

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file '{MODEL_PATH}' not found. Please train the model first.")

model = joblib.load(MODEL_PATH)

class PredictionRequest(BaseModel):
    features: list[float]

class BatchPredictionRequest(BaseModel):
    samples: List[List[float]]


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
    

@app.post("/batch_predict")
def batch_predict(req: BatchPredictionRequest):
    if len(req.samples) == 0:
        raise HTTPException("You must send at least one sample!")

    for features in req.samples:
        if len(features) != 30:
            raise HTTPException("Each sample must have exactly 30 features!")

    X = np.array(req.samples)
    preds = int(model.predict(X)[0])
    probs = model.predict_proba(X)[0]

    results = []
    for pred, prob in zip(preds, probs):
        results.append({
            "prediction": CLASSES[pred],
            "probabilities": {
                CLASSES[i]: float(prob[i]) for i in range(len(prob))
            }
        })
    
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        for i, res in enumerate(results):
            cursor.execute('''INSERT INTO batch_predictions 
                            (prediction, confidence) VALUES (?, ?)''',
                         (res['prediction'], max(res['probabilities'].values())))
        conn.commit()
        conn.close()
    except:
        pass

    return {
        "count": len(results),
        "predictions": results
    }


@app.get("/")
def root():
    return {"message": "Breast Cancer Classifier API", "endpoints": ["/predict", "/batch_predict", "/docs"]}