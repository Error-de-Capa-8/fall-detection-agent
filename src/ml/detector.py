"""Detector en tiempo real: ventana deslizante + modelo entrenado.

Si todavía no existe models/modelo_caidas.joblib, usa la línea base heurística,
así se puede probar el sistema completo (cámara → voz → Telegram) antes de
entrenar.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.ml.linea_base import LineaBaseHeuristica
from src.ml.variables import NOMBRES_VARIABLES, variables_ventana


class VentanaDeslizante:
    """Guarda los esqueletos de los últimos `ventana_s` segundos."""

    def __init__(self, ventana_s: float) -> None:
        self.ventana_s = ventana_s
        self._datos: deque[tuple[float, np.ndarray]] = deque()

    def agregar(self, t: float, esqueleto: np.ndarray) -> None:
        self._datos.append((t, esqueleto))
        while self._datos and t - self._datos[0][0] > self.ventana_s:
            self._datos.popleft()

    def limpiar(self) -> None:
        self._datos.clear()

    def arreglos(self) -> tuple[np.ndarray, np.ndarray]:
        if not self._datos:
            return np.empty(0), np.empty((0, 33, 4))
        t, e = zip(*self._datos)
        return np.array(t), np.stack(e)


class DetectorCaidas:
    def __init__(self, ruta_modelo: Path, ventana_s: float, post_s: float, umbral_manual: str = "") -> None:
        if ruta_modelo.exists():
            paquete = joblib.load(ruta_modelo)
            if list(paquete["variables"]) != NOMBRES_VARIABLES:
                raise ValueError(
                    "El modelo se entrenó con otras variables. Vuelva a correr "
                    "scripts/construir_dataset.py y scripts/entrenar.py."
                )
            self.modelo = paquete["modelo"]
            self.umbral = float(paquete["umbral"])
            self.nombre = paquete["nombre"]
            self.ventana_s = float(paquete["ventana_s"])
            self.post_s = float(paquete["post_s"])
        else:
            self.modelo = LineaBaseHeuristica().fit()
            self.umbral = 0.99  # las tres condiciones de la regla
            self.nombre = "línea base heurística (aún no hay modelo entrenado)"
            self.ventana_s = ventana_s
            self.post_s = post_s
        if umbral_manual:
            self.umbral = float(umbral_manual)

    def probabilidad(self, t: np.ndarray, esqueletos: np.ndarray, aspecto: float) -> float | None:
        x = variables_ventana(t, esqueletos, aspecto, self.ventana_s, self.post_s)
        if x is None:
            return None
        X = pd.DataFrame([x], columns=NOMBRES_VARIABLES)
        return float(self.modelo.predict_proba(X)[0, 1])
