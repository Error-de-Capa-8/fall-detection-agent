"""Métricas y elección del umbral (Semana 6).

Las caídas son raras, así que la exactitud engaña. Se reportan recall, precisión,
F2 (que pesa más el recall), precisión promedio (área bajo la curva PR) y
falsas alarmas por hora. El umbral se elige por costo esperado: no detectar una
caída (falso negativo) cuesta más que una falsa alarma (falso positivo).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    fbeta_score,
    precision_score,
    recall_score,
)


def metricas(y: np.ndarray, p: np.ndarray, umbral: float) -> dict:
    pred = (p >= umbral).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "recall": recall_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "f2": fbeta_score(y, pred, beta=2, zero_division=0),
        "ap": average_precision_score(y, p) if 0 < y.sum() < len(y) else float("nan"),
        "vp": int(tp), "fp": int(fp), "fn": int(fn), "vn": int(tn),
    }


def umbral_por_costo(y: np.ndarray, p: np.ndarray, costo_fn: float, costo_fp: float) -> float:
    """Umbral que minimiza costo_fn * FN + costo_fp * FP. En empate, el más bajo (más recall)."""
    candidatos = np.unique(np.concatenate([p, [0.5]]))
    mejor_u, mejor_c = 0.5, np.inf
    for u in candidatos:
        pred = p >= u
        fn = np.sum((y == 1) & ~pred)
        fp = np.sum((y == 0) & pred)
        costo = costo_fn * fn + costo_fp * fp
        if costo < mejor_c - 1e-12:
            mejor_u, mejor_c = float(u), costo
    return mejor_u


def falsas_alarmas_por_hora(
    df: pd.DataFrame, p: np.ndarray, umbral: float, ventana_s: float, refractario_s: float = 30.0
) -> float:
    """Alarmas en videos sin caídas, contando una sola alarma por cada `refractario_s` segundos."""
    df = df.assign(_p=p)
    sin_caida = df.groupby("video")["etiqueta"].transform("max") == 0
    df = df[sin_caida]
    if df.empty:
        return float("nan")
    alarmas, horas = 0, 0.0
    for _, v in df.sort_values("t_fin").groupby("video"):
        horas += (v["t_fin"].max() - v["t_fin"].min() + ventana_s) / 3600
        ultima = -np.inf
        for t, prob in zip(v["t_fin"], v["_p"]):
            if prob >= umbral and t - ultima >= refractario_s:
                alarmas += 1
                ultima = t
    return alarmas / horas if horas > 0 else float("nan")
