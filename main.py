from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

RUTA_MODELO = Path(__file__).parent / "modelo_mantenimiento.pkl"

if not RUTA_MODELO.exists():
    raise RuntimeError("Falta modelo_mantenimiento.pkl. Ejecuta entrenar_modelo.py primero.")

modelo = joblib.load(RUTA_MODELO)

app = FastAPI(title="API Costo Mantenimiento")


class ConsultaKm(BaseModel):
    kilometros_miles: float = Field(..., gt=0, examples=[100])


@app.get("/")
def estado():
    return {"ok": True, "docs": "/docs"}


@app.post("/predecir")
def predecir(data: ConsultaKm):
    try:
        entrada = pd.DataFrame({"kilometros": [data.kilometros_miles]})
        pred_miles = float(modelo.predict(entrada)[0])
        return {
            "kilometros_miles": data.kilometros_miles,
            "costo_estimado_miles_cop": round(pred_miles, 2),
            "costo_estimado_cop": round(pred_miles * 1000, 2),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))