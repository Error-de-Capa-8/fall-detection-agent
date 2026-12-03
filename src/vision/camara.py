"""Lectura de la cámara con OpenCV.

El celular, conectado por USB con DroidCam, aparece en el computador como una
webcam más, así que se abre igual que cualquier cámara: por su índice.
"""
from __future__ import annotations

import sys
import time

import cv2
import numpy as np


def _backend() -> int:
    # En Windows, DirectShow abre las cámaras virtuales (DroidCam) más rápido.
    return cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY


def redimensionar(frame: np.ndarray, ancho: int) -> np.ndarray:
    """Reduce el frame a `ancho` píxeles conservando la proporción."""
    alto_orig, ancho_orig = frame.shape[:2]
    if ancho_orig <= ancho:
        return frame
    alto = int(round(alto_orig * ancho / ancho_orig))
    return cv2.resize(frame, (ancho, alto), interpolation=cv2.INTER_AREA)


class Camara:
    """Envuelve cv2.VideoCapture y devuelve (marca_de_tiempo, frame reducido)."""

    def __init__(self, indice: int, ancho_proceso: int = 640) -> None:
        self.indice = indice
        self.ancho_proceso = ancho_proceso
        self._cap = cv2.VideoCapture(indice, _backend())
        if not self._cap.isOpened():
            raise RuntimeError(
                f"No se pudo abrir la cámara {indice}. Revise que el cliente de DroidCam "
                "esté abierto y conectado por USB, y pruebe otros índices con "
                "`python scripts/listar_camaras.py`."
            )
        # DroidCam entrega 640x480 por defecto; se pide esa resolución.
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    def leer(self) -> tuple[float, np.ndarray] | None:
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        return time.monotonic(), redimensionar(frame, self.ancho_proceso)

    def cerrar(self) -> None:
        self._cap.release()


def listar_camaras(max_indice: int = 6) -> list[tuple[int, int, int]]:
    """Prueba los índices 0..max_indice y devuelve (índice, ancho, alto) de las que abren."""
    encontradas = []
    for i in range(max_indice + 1):
        cap = cv2.VideoCapture(i, _backend())
        if cap.isOpened():
            ok, frame = cap.read()
            if ok and frame is not None:
                encontradas.append((i, frame.shape[1], frame.shape[0]))
        cap.release()
    return encontradas
