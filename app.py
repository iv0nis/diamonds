"""
app.py — FastAPI para Hugging Face Spaces.
Predice el precio de un diamante a partir de sus características.
"""

import pickle
import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="Diamond Price Predictor")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

# --- Cargar modelo ---
with open("model.pkl", "rb") as f:
    bundle = pickle.load(f)

model = bundle["model"]
encoder = bundle["encoder"]

# Orden de categorías (debe coincidir con train.py)
CUT_ORDER = ["Fair", "Good", "Very Good", "Premium", "Ideal"]
COLOR_ORDER = ["J", "I", "H", "G", "F", "E", "D"]
CLARITY_ORDER = ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]


class DiamondInput(BaseModel):
    carat: float
    cut: str
    color: str
    clarity: str
    depth: float = 61.7    # media del dataset
    table: float = 57.5    # media del dataset


class PredictionOutput(BaseModel):
    price_usd: int
    confidence_note: str


@app.get("/")
def root():
    return {"status": "ok", "model": "RandomForestRegressor", "dataset": "diamonds (ggplot2)"}


@app.post("/predict", response_model=PredictionOutput)
def predict(data: DiamondInput):
    # Validaciones
    if data.cut not in CUT_ORDER:
        return {"error": f"cut debe ser uno de {CUT_ORDER}"}
    if data.color not in COLOR_ORDER:
        return {"error": f"color debe ser uno de {COLOR_ORDER}"}
    if data.clarity not in CLARITY_ORDER:
        return {"error": f"clarity debe ser uno de {CLARITY_ORDER}"}

    # Codificar categorías
    encoded = encoder.transform([[data.cut, data.color, data.clarity]])
    cut_enc, color_enc, clarity_enc = encoded[0]

    features = np.array([[data.carat, cut_enc, color_enc, clarity_enc, data.depth, data.table]])
    price = int(model.predict(features)[0])

    return PredictionOutput(
        price_usd=max(price, 326),   # mínimo real del dataset
        confidence_note="Estimación basada en 53.940 diamantes reales (GIA).",
    )
