# Practical Task: Deploy ML Model with FastAPI and Docker

## Dataset
Breast Cancer Dataset

## Model
RandomForestClassifier

## Run locally
uvicorn main:app --reload

## Build Docker
docker build -t ml-fastapi-app .

## Run Docker
docker run -p 8000:8000 ml-fastapi-app