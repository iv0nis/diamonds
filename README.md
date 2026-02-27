---
title: Diamond Price Predictor
emoji: 💎
colorFrom: gray
colorTo: red
sdk: docker
app_port: 7860
---

# Diamond Price Predictor API

FastAPI backend para el predictor interactivo de precios de diamantes.

**Endpoint:** `POST /predict`

```json
{
  "carat": 0.9,
  "cut": "Ideal",
  "color": "E",
  "clarity": "VS1"
}
```

Entrena el modelo ejecutando `train.py` antes de arrancar el servidor.
