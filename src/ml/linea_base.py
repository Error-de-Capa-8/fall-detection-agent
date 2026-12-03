"""Línea base heurística: una regla fija, sin aprendizaje (Semana 6).

Sirve para responder la pregunta del jurado: ¿por qué hace falta IA y no un if?
Si el modelo entrenado no le gana a esta regla, eso es un hallazgo y se reporta.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from src.ml.variables import NOMBRES_VARIABLES


def _matriz(X) -> np.ndarray:
    if hasattr(X, "columns"):
        return X[NOMBRES_VARIABLES].to_numpy(dtype=float)
    return np.asarray(X, dtype=float)


class LineaBaseHeuristica(BaseEstimator, ClassifierMixin):
    """Cuenta cuántas de tres condiciones se cumplen y lo devuelve como «probabilidad».

    1. La cadera bajó rápido.
    2. El torso terminó inclinado (casi horizontal).
    3. La persona quedó quieta al final.
    """

    def __init__(self, vel_cadera: float = 2.5, angulo_final: float = 50.0, movimiento: float = 0.5):
        self.vel_cadera = vel_cadera
        self.angulo_final = angulo_final
        self.movimiento = movimiento

    def fit(self, X=None, y=None):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X) -> np.ndarray:
        M = _matriz(X)
        i = {n: k for k, n in enumerate(NOMBRES_VARIABLES)}
        condiciones = (
            (M[:, i["vel_max_cadera"]] > self.vel_cadera).astype(float)
            + (M[:, i["angulo_torso_final"]] > self.angulo_final).astype(float)
            + (M[:, i["movimiento_final"]] < self.movimiento).astype(float)
        )
        p = condiciones / 3.0
        return np.column_stack([1 - p, p])

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.99).astype(int)
