"""De videos etiquetados a una tabla de ventanas (Semana 4).

Cada video se recorre con ventanas deslizantes. Cada ventana se convierte en
variables y recibe una etiqueta:

* 1 (caída):    la caída terminó dentro de la ventana, con algo de margen.
* 0 (normal):   lejos de cualquier caída.
* zona gris:    ventanas que tocan una caída pero no la contienen completa.
                Se descartan para no confundir al modelo con etiquetas dudosas.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.ml.variables import NOMBRES_VARIABLES, variables_ventana

GRIS = -1
COLUMNAS_ETIQUETAS = ["video", "persona", "caida_inicio_s", "caida_fin_s", "split"]


def leer_etiquetas(ruta: Path) -> pd.DataFrame:
    """Lee data/etiquetas.csv. Un video sin caídas lleva las columnas de caída vacías."""
    df = pd.read_csv(ruta, dtype={"video": str, "persona": str, "split": str})
    faltan = set(COLUMNAS_ETIQUETAS) - set(df.columns)
    if faltan:
        raise ValueError(f"A {ruta} le faltan las columnas: {sorted(faltan)}")
    df["split"] = df["split"].fillna("entrenamiento").str.strip().str.lower()
    return df


def caidas_de(df_video: pd.DataFrame) -> list[tuple[float, float]]:
    filas = df_video.dropna(subset=["caida_inicio_s", "caida_fin_s"])
    return [(float(a), float(b)) for a, b in zip(filas["caida_inicio_s"], filas["caida_fin_s"])]


def etiquetar(t_fin: float, ventana_s: float, caidas: list[tuple[float, float]]) -> int:
    t_ini = t_fin - ventana_s
    for _, fin in caidas:
        if t_ini + 0.25 <= fin <= t_fin - 0.25:
            return 1
    for inicio, fin in caidas:
        if t_fin > inicio - 0.5 and t_ini < fin + ventana_s:
            return GRIS
    return 0


def ventanas_de_video(
    t: np.ndarray,
    esqueletos: np.ndarray,
    aspecto: float,
    caidas: list[tuple[float, float]],
    ventana_s: float,
    post_s: float,
    paso_s: float,
) -> list[dict]:
    filas = []
    if len(t) == 0:
        return filas
    for t_fin in np.arange(t[0] + ventana_s, t[-1] + 1e-9, paso_s):
        etiqueta = etiquetar(t_fin, ventana_s, caidas)
        if etiqueta == GRIS:
            continue
        en_ventana = (t > t_fin - ventana_s) & (t <= t_fin)
        x = variables_ventana(t[en_ventana], esqueletos[en_ventana], aspecto, ventana_s, post_s)
        if x is None:
            continue
        fila = {"t_fin": round(float(t_fin), 3), "etiqueta": etiqueta}
        fila.update(dict(zip(NOMBRES_VARIABLES, x)))
        filas.append(fila)
    return filas
