"""Variables cinemáticas por ventana (Semana 4: ingeniería de atributos).

Los 33 puntos crudos de cada frame no dicen «caída»; estas variables físicas sí.
Todas las distancias se dividen por la longitud hombro–cadera de la persona,
para que no dependan de qué tan lejos esté de la cámara. Las velocidades se
calculan con la marca de tiempo real de cada frame, no con el número de frame,
porque la cámara no siempre entrega los mismos fps.
"""
from __future__ import annotations

import numpy as np

from src.vision.pose import CADERA_DER, CADERA_IZQ, HOMBRO_DER, HOMBRO_IZQ, NARIZ

NOMBRES_VARIABLES = [
    "vel_max_cadera",       # mayor velocidad de bajada de la cadera (longitudes de torso por segundo)
    "descenso_cadera",      # cuánto bajó la cadera entre el inicio y el final de la ventana
    "vel_max_cabeza",       # mayor velocidad de bajada de la cabeza
    "angulo_torso_inicio",  # inclinación del torso al inicio (0° = de pie, 90° = acostado)
    "angulo_torso_final",   # inclinación del torso al final
    "vel_max_angulo",       # mayor velocidad de cambio de la inclinación (°/s)
    "aspecto_final",        # ancho/alto del cuerpo al final (de pie < 1, acostado > 1)
    "cambio_aspecto",       # cuánto cambió ancho/alto entre el inicio y el final
    "movimiento_final",     # movimiento medio en el tramo final: bajo = persona quieta
]

MIN_FRAMES = 6          # frames con persona necesarios para calcular una ventana
MIN_COBERTURA = 0.6     # fracción mínima de frames con persona detectada


def _suavizar(x: np.ndarray, k: int = 3) -> np.ndarray:
    """Promedio móvil corto para que el temblor de MediaPipe no parezca un movimiento."""
    if len(x) < k:
        return x
    return np.convolve(x, np.ones(k) / k, mode="valid")


def _media_segura(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else 0.0


def angulo_torso(esqueletos: np.ndarray, aspecto: float) -> np.ndarray:
    """Inclinación del torso en cada frame: 0° = de pie o sentado erguido, 90° = acostado.

    Es la misma medida de `angulo_torso_*`. Devuelve NaN en los frames sin persona o en los
    que no se ve al menos un hombro y una cadera.
    """
    e = np.asarray(esqueletos, dtype=float)
    if e.ndim != 3 or len(e) == 0:
        return np.empty(0)
    puntos = e[:, :, :2].copy()
    puntos[..., 0] *= aspecto  # x e y en las mismas unidades
    hombros = (puntos[:, HOMBRO_IZQ] + puntos[:, HOMBRO_DER]) / 2
    caderas = (puntos[:, CADERA_IZQ] + puntos[:, CADERA_DER]) / 2
    torso = hombros - caderas
    angulo = np.degrees(np.arctan2(np.abs(torso[:, 0]), -torso[:, 1]))
    with np.errstate(invalid="ignore"):
        visible = (np.fmax(e[:, HOMBRO_IZQ, 3], e[:, HOMBRO_DER, 3]) > 0.5) & (
            np.fmax(e[:, CADERA_IZQ, 3], e[:, CADERA_DER, 3]) > 0.5
        )
    angulo[~visible] = np.nan
    return angulo


def variables_ventana(
    t: np.ndarray, esqueletos: np.ndarray, aspecto: float, ventana_s: float, post_s: float
) -> np.ndarray | None:
    """Calcula las variables de una ventana.

    t:          (N,) marcas de tiempo en segundos.
    esqueletos: (N, 33, 4) puntos de MediaPipe; NaN en frames sin persona.
    aspecto:    ancho/alto de la imagen (para que x e y estén en la misma escala).
    Devuelve un arreglo con len(NOMBRES_VARIABLES) valores, o None si no hay datos suficientes.
    """
    t = np.asarray(t, dtype=float)
    esqueletos = np.asarray(esqueletos, dtype=float)
    if len(t) == 0:
        return None
    validos = ~np.isnan(esqueletos[:, 0, 0])
    if validos.sum() < MIN_FRAMES or validos.mean() < MIN_COBERTURA:
        return None

    tv = t[validos]
    if tv[-1] - tv[0] < 0.5 * ventana_s:
        return None
    puntos = esqueletos[validos, :, :2].copy()
    visibles = esqueletos[validos, :, 3] > 0.5
    puntos[..., 0] *= aspecto  # x e y quedan en las mismas unidades

    hombros = (puntos[:, HOMBRO_IZQ] + puntos[:, HOMBRO_DER]) / 2
    caderas = (puntos[:, CADERA_IZQ] + puntos[:, CADERA_DER]) / 2
    escala = float(np.median(np.linalg.norm(hombros - caderas, axis=1)))
    if escala < 1e-3:
        return None
    puntos /= escala
    hombros /= escala
    caderas /= escala

    dt = np.maximum(np.diff(tv), 1e-3)
    n = len(tv)
    q = max(2, n // 4)  # primer y último cuarto de la ventana
    inicio, final = slice(0, q), slice(n - q, n)

    # En la imagen, y crece hacia abajo: velocidad positiva = bajando.
    vel_cadera = _suavizar(np.diff(caderas[:, 1]) / dt)
    vel_cabeza = _suavizar(np.diff(puntos[:, NARIZ, 1]) / dt)

    torso = hombros - caderas
    angulo = np.degrees(np.arctan2(np.abs(torso[:, 0]), -torso[:, 1]))
    vel_angulo = _suavizar(np.abs(np.diff(angulo)) / dt)

    aspectos = np.full(n, np.nan)
    for i in range(n):
        p = puntos[i][visibles[i]]
        if len(p) >= 4:
            ancho = np.ptp(p[:, 0])
            alto = np.ptp(p[:, 1])
            aspectos[i] = ancho / max(alto, 1e-3)

    # Inmovilidad: movimiento medio de todos los puntos en el tramo final.
    en_post = np.where(tv >= tv[-1] - post_s)[0]
    if len(en_post) < 2:
        en_post = np.arange(max(0, n - 2), n)
    desplaz = []
    for a, b in zip(en_post[:-1], en_post[1:]):
        ambos = visibles[a] & visibles[b]
        if ambos.sum() >= 4:
            d = np.linalg.norm(puntos[b][ambos] - puntos[a][ambos], axis=1).mean()
            desplaz.append(d / max(tv[b] - tv[a], 1e-3))
    movimiento_final = float(np.mean(desplaz)) if desplaz else 0.0

    aspecto_ini = _media_segura(aspectos[inicio])
    aspecto_fin = _media_segura(aspectos[final])
    return np.array(
        [
            float(vel_cadera.max()) if len(vel_cadera) else 0.0,
            float(caderas[final, 1].mean() - caderas[inicio, 1].mean()),
            float(vel_cabeza.max()) if len(vel_cabeza) else 0.0,
            float(angulo[inicio].mean()),
            float(angulo[final].mean()),
            float(vel_angulo.max()) if len(vel_angulo) else 0.0,
            aspecto_fin,
            aspecto_fin - aspecto_ini,
            movimiento_final,
        ],
        dtype=float,
    )
