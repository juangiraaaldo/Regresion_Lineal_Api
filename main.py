from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from pathlib import Path
import joblib
import pandas as pd

RUTA_MODELO = Path(__file__).parent / "modelo_mantenimiento.pkl"

if not RUTA_MODELO.exists():
    raise RuntimeError("Falta modelo_mantenimiento.pkl. Ejecuta entrenar_modelo.py primero.")

modelo = joblib.load(RUTA_MODELO)
ultima_prediccion: dict | None = None

app = FastAPI(title="API Costo Mantenimiento")


class ConsultaKm(BaseModel):
    kilometros_miles: float = Field(
        ...,
        gt=0,
        le=10_000_000,  # Permite valores altos; quita 'le' si quieres sin límite superior
        examples=[100, 5000],
    )


@app.get("/")
def estado():
    return {"ok": True, "docs": "/docs", "ultima_prediccion_endpoint": "/ultima-prediccion"}


@app.get("/ultima-prediccion")
def obtener_ultima_prediccion():
    if ultima_prediccion is None:
        raise HTTPException(
            status_code=404,
            detail="Aún no se ha realizado ninguna predicción (haz un POST a /predecir primero)."
        )
    return ultima_prediccion


@app.post("/predecir")
def predecir(data: ConsultaKm):
    global ultima_prediccion
    try:
        entrada = pd.DataFrame({"kilometros": [data.kilometros_miles]})
        pred_miles = float(modelo.predict(entrada)[0])
        resultado = {
            "kilometros_miles": data.kilometros_miles,
            "costo_estimado_miles_cop": round(pred_miles, 2),
            "costo_estimado_cop": round(pred_miles * 1000, 2),
        }
        ultima_prediccion = resultado
        return resultado
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
