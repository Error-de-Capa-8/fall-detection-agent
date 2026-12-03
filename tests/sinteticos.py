"""Esqueletos sintéticos para probar el código sin cámara ni videos.

Generan secuencias simples (de pie, caída, sentarse, acostarse, agacharse) con
el mismo formato que MediaPipe: arreglos (N, 33, 4) con x, y normalizados.
NO sirven para entrenar el modelo real: solo para comprobar que el código corre.
"""
from __future__ import annotations

import numpy as np

ASPECTO = 640 / 360

# (a lo largo del cuerpo, de lado), en longitudes de torso, medido desde la cadera
_FORMA = {
    0: (1.45, 0.0), 1: (1.5, -0.05), 2: (1.5, -0.08), 3: (1.5, -0.1), 4: (1.5, 0.05), 5: (1.5, 0.08),
    6: (1.5, 0.1), 7: (1.45, -0.15), 8: (1.45, 0.15), 9: (1.35, -0.04), 10: (1.35, 0.04),
    11: (1.0, -0.25), 12: (1.0, 0.25), 13: (0.6, -0.3), 14: (0.6, 0.3), 15: (0.2, -0.3), 16: (0.2, 0.3),
    17: (0.1, -0.32), 18: (0.1, 0.32), 19: (0.1, -0.3), 20: (0.1, 0.3), 21: (0.12, -0.28), 22: (0.12, 0.28),
    23: (0.0, -0.15), 24: (0.0, 0.15), 25: (-1.0, -0.12), 26: (-1.0, 0.12), 27: (-2.0, -0.12),
    28: (-2.0, 0.12), 29: (-2.1, -0.14), 30: (-2.1, 0.14), 31: (-2.1, -0.05), 32: (-2.1, 0.05),
}


def esqueleto(cadera_x: float, cadera_y: float, angulo_grados: float, torso: float = 0.18) -> np.ndarray:
    """Un esqueleto con la cadera en (x, y) y el torso inclinado `angulo` (0 = de pie)."""
    th = np.radians(angulo_grados)
    eje = np.array([np.sin(th), -np.cos(th)])   # de la cadera hacia la cabeza
    lado = np.array([np.cos(th), np.sin(th)])
    e = np.zeros((33, 4), dtype=np.float32)
    for i, (a, l) in _FORMA.items():
        p = np.array([cadera_x, cadera_y]) + torso * (a * eje + l * lado)
        e[i, 0] = p[0] / ASPECTO  # a coordenadas normalizadas de la imagen
        e[i, 1] = p[1]
        e[i, 3] = 0.95
    return e


def _suave(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    return x * x  # acelera, como una caída


def secuencia(tipo: str, duracion: float = 20.0, fps: float = 15.0, t_evento: float = 8.0,
              rng: np.random.Generator | None = None, torso: float = 0.18):
    """Devuelve (t, esqueletos, (inicio, fin) del evento)."""
    rng = rng or np.random.default_rng(0)
    t = np.arange(0, duracion, 1 / fps)
    x0 = 0.6 + rng.uniform(-0.1, 0.1)
    dur = {"caida": 0.8, "sentarse": 1.3, "acostarse": 3.0, "agacharse": 1.0, "de_pie": 1.0}[tipo]
    k = torso / 0.18  # los desplazamientos escalan con el tamaño de la persona en la imagen
    esqs = []
    for ti in t:
        avance = (ti - t_evento) / dur
        x = x0 + 0.01 * np.sin(ti)
        if tipo == "caida":
            a = _suave(avance)
            y, ang = 0.55 + 0.27 * k * a, 85 * a
        elif tipo == "sentarse":
            a = np.clip(avance, 0, 1)
            y, ang = 0.55 + 0.12 * k * a, 15 * a
        elif tipo == "acostarse":
            a = np.clip(avance, 0, 1)
            y, ang = 0.55 + 0.2 * k * a, 85 * a
        elif tipo == "agacharse":
            a = np.clip(1 - abs(avance - 1), 0, 1) if 0 <= avance <= 2 else 0.0
            y, ang = 0.55 + 0.05 * k * a, 50 * a
        else:
            y, ang = 0.55, 2 * np.sin(ti * 2)
        e = esqueleto(x, y, ang, torso)
        e[:, :2] += rng.normal(0, 0.002, size=(33, 2))
        esqs.append(e)
    esqs = np.stack(esqs)
    evento = (t_evento, t_evento + dur)
    return t, esqs, evento
