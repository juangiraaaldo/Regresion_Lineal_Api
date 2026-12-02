import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

datos = {
    "kilometros": [10, 20, 30, 40, 50, 60, 70, 80],
    "costo": [150, 190, 220, 270, 300, 340, 380, 420],
}
df = pd.DataFrame(datos)

X = df[["kilometros"]]
y = df["costo"]

modelo = LinearRegression()
modelo.fit(X, y)

r2 = r2_score(y, modelo.predict(X))
joblib.dump(modelo, "modelo_mantenimiento.pkl")

print(f"Listo -> modelo_mantenimiento.pkl guardado | R² = {r2:.4f}")