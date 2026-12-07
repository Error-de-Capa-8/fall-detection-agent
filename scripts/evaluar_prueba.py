"""Paso 4: evaluación final con las personas reservadas para prueba.

Úselo UNA sola vez, al final. Si después de ver estos números cambia algo del
modelo, la prueba deja de ser una prueba (Semana 4).

Uso: python scripts/evaluar_prueba.py
"""
import json

import joblib
import pandas as pd

import _raiz  # noqa: F401

from src.config import DIR_REPORTES, RUTA_MODELO, RUTA_VENTANAS
from src.ml.evaluacion import falsas_alarmas_por_hora, metricas
from src.ml.linea_base import LineaBaseHeuristica
from src.ml.variables import NOMBRES_VARIABLES


def main() -> None:
    if not RUTA_MODELO.exists():
        raise SystemExit("No hay modelo entrenado. Corra primero scripts/entrenar.py")
    paquete = joblib.load(RUTA_MODELO)
    df = pd.read_csv(RUTA_VENTANAS, dtype={"persona": str, "video": str, "split": str})
    prueba = df[df["split"] == "prueba"].reset_index(drop=True)
    if prueba.empty:
        raise SystemExit("No hay videos con split = prueba en data/etiquetas.csv")

    X, y = prueba[NOMBRES_VARIABLES], prueba["etiqueta"].to_numpy()
    resultados = {}
    for nombre, modelo, umbral in [
        (paquete["nombre"], paquete["modelo"], paquete["umbral"]),
        ("Regla fija", LineaBaseHeuristica().fit(), 0.99),
    ]:
        p = modelo.predict_proba(X)[:, 1]
        m = metricas(y, p, umbral)
        m["falsas_alarmas_hora"] = falsas_alarmas_por_hora(prueba, p, umbral, paquete["ventana_s"])
        resultados[nombre] = m

    print(f"Prueba final: {len(y)} ventanas ({int(y.sum())} de caída), personas: "
          f"{', '.join(sorted(prueba['persona'].unique()))}\n")
    tabla = pd.DataFrame(resultados).T[["recall", "precision", "f2", "ap", "falsas_alarmas_hora", "vp", "fn", "fp", "vn"]]
    print(tabla.round(3).to_string())
    # Por persona: muestra si el modelo funciona igual con cada una (por ejemplo, los sujetos de un
    # dataset público contra los videos grabados en el cuarto de la demo).
    p_modelo = paquete["modelo"].predict_proba(X)[:, 1]
    por_persona = {}
    for persona, filas in prueba.groupby("persona"):
        idx = filas.index.to_numpy()
        m = metricas(y[idx], p_modelo[idx], paquete["umbral"])
        m["falsas_alarmas_hora"] = falsas_alarmas_por_hora(
            filas.reset_index(drop=True), p_modelo[idx], paquete["umbral"], paquete["ventana_s"])
        m["ventanas"], m["caidas"] = int(len(idx)), int(y[idx].sum())
        por_persona[persona] = m
    print(f"\n{paquete['nombre']} por persona:")
    tabla_p = pd.DataFrame(por_persona).T[["ventanas", "caidas", "recall", "precision", "f2", "falsas_alarmas_hora",
                                           "vp", "fn", "fp"]]
    print(tabla_p.round(3).to_string())
    resultados["por_persona"] = por_persona

    DIR_REPORTES.mkdir(parents=True, exist_ok=True)
    (DIR_REPORTES / "prueba_final.json").write_text(
        json.dumps(resultados, indent=2, ensure_ascii=False, default=float), encoding="utf-8"
    )
    print(f"\nGuardado en {DIR_REPORTES / 'prueba_final.json'}")


if __name__ == "__main__":
    main()
