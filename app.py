"""REST API exposing the house price model (predict + retrain)."""
import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from model_pipeline import (evaluate_model, load_model, predict_price,
                            prepare_data, save_model, train_model)

MODEL_PATH = os.getenv("MODEL_PATH", "model.joblib")
DATA_PATH = "data/houses.csv"

app = FastAPI(title="House price API", version="1.0")

try:
    model = load_model(MODEL_PATH)
    print("Model loaded from", MODEL_PATH)
except FileNotFoundError:
    model = None
    print(f"WARNING: {MODEL_PATH} not found - run: python main.py --step train")


class HouseFeatures(BaseModel):
    features: dict

    model_config = {
        "json_schema_extra": {
            "example": {
                "features": {
                    "location": "El Kantaoui", "city": "Hammam Sousse",
                    "governorate": "Sousse", "Area": 200, "pieces": 6, "room": 4,
                    "bathroom": 2, "age": "1-5 ", "state": 1, "latt": 35.89,
                    "long": 10.58, "distance_to_capital": 108.7, "garage": 1,
                    "garden": 0, "concierge": 0, "beach_view": 0,
                    "mountain_view": 0, "pool": 0, "elevator": 0,
                    "furnished": 0, "equipped_kitchen": 1,
                    "central_heating": 0, "air_conditioning": 1,
                }
            }
        }
    }


class RetrainParams(BaseModel):
    n_estimators: int = 200


@app.get("/")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
def predict(body: HouseFeatures):
    """Predict a house price in TND.

    Args: features (dict) with the characteristics of the house.
    Returns: dict with the predicted price.
    Raises: HTTPException if the model is missing or the input is invalid.
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Train it first.")
    try:
        return {"prediction": predict_price(model, body.features)}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Prediction error: {exc}")


@app.post("/retrain")
def retrain(params: RetrainParams):
    """Retrain the model with new hyperparameters and reload it."""
    global model
    try:
        X_train, X_test, y_train, y_test = prepare_data(DATA_PATH)
        model = train_model(X_train, y_train, n_estimators=params.n_estimators)
        save_model(model, MODEL_PATH)
        return {"status": "retrained", "metrics": evaluate_model(model, X_test, y_test)}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Retrain error: {exc}")
