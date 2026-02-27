"""
train.py — Entrena RandomForestRegressor sobre el dataset de diamantes.
Ejecutar una vez para generar model.pkl.
"""

import pickle
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder
from sklearn.metrics import mean_absolute_error, r2_score

# --- Dataset ---
# diamonds.csv viene del paquete ggplot2 (53940 filas)
# Descargable: https://raw.githubusercontent.com/tidyverse/ggplot2/main/data-raw/diamonds.csv
df = pd.read_csv("diamonds.csv")

# --- Codificación ordinal (preserva orden natural) ---
cut_order = ["Fair", "Good", "Very Good", "Premium", "Ideal"]
color_order = ["J", "I", "H", "G", "F", "E", "D"]           # D = mejor
clarity_order = ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]

enc = OrdinalEncoder(categories=[cut_order, color_order, clarity_order])
df[["cut_enc", "color_enc", "clarity_enc"]] = enc.fit_transform(df[["cut", "color", "clarity"]])

FEATURES = ["carat", "cut_enc", "color_enc", "clarity_enc", "depth", "table"]
TARGET = "price"

X = df[FEATURES]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- Modelo ---
model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# --- Evaluación ---
preds = model.predict(X_test)
mae = mean_absolute_error(y_test, preds)
r2 = r2_score(y_test, preds)
print(f"MAE: ${mae:.0f}  |  R²: {r2:.4f}")

# --- Guardar ---
with open("model.pkl", "wb") as f:
    pickle.dump({"model": model, "encoder": enc}, f)

print("model.pkl guardado.")
