"""Extracción del esqueleto con MediaPipe Pose (Semana 8: transfer learning).

MediaPipe Pose Landmarker es una red convolucional preentrenada y congelada.
Se usa la versión *lite*, la más liviana, que corre en CPU en tiempo real.
Devuelve 33 puntos por persona; cada punto tiene (x, y, z, visibilidad), con
x e y normalizados entre 0 y 1 respecto al ancho y alto de la imagen.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import cv2
import numpy as np

URL_MODELO_POSE = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
N_PUNTOS = 33

# Índices de los puntos que usa el proyecto (numeración oficial de MediaPipe)
NARIZ = 0
HOMBRO_IZQ, HOMBRO_DER = 11, 12
CADERA_IZQ, CADERA_DER = 23, 24

# Conexiones para dibujar el esqueleto (cuerpo, sin la cara)
CONEXIONES = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
]


def esqueleto_vacio() -> np.ndarray:
    """Arreglo (33, 4) lleno de NaN: frame sin persona detectada."""
    return np.full((N_PUNTOS, 4), np.nan, dtype=np.float32)


def asegurar_modelo_pose(ruta: Path) -> Path:
    """Descarga el modelo de MediaPipe la primera vez (unos 5 MB)."""
    if ruta.exists():
        return ruta
    ruta.parent.mkdir(parents=True, exist_ok=True)
    print(f"Descargando el modelo de pose en {ruta} ...")
    temporal = ruta.with_suffix(".descargando")
    urllib.request.urlretrieve(URL_MODELO_POSE, temporal)
    temporal.replace(ruta)
    return ruta


class DetectorPose:
    """Convierte cada frame en un arreglo (33, 4) con los puntos del esqueleto."""

    def __init__(self, ruta_modelo: Path) -> None:
        import mediapipe as mp
        from mediapipe.tasks.python.core.base_options import BaseOptions
        from mediapipe.tasks.python import vision

        self._mp = mp
        opciones = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(asegurar_modelo_pose(ruta_modelo))),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._detector = vision.PoseLandmarker.create_from_options(opciones)
        self._ultimo_ms = -1

    def procesar(self, frame_bgr: np.ndarray, t_s: float) -> np.ndarray:
        """Devuelve (33, 4) con x, y, z, visibilidad; NaN si no hay persona."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        imagen = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        # El modo VIDEO exige marcas de tiempo estrictamente crecientes.
        ms = max(int(t_s * 1000), self._ultimo_ms + 1)
        self._ultimo_ms = ms
        resultado = self._detector.detect_for_video(imagen, ms)
        if not resultado.pose_landmarks:
            return esqueleto_vacio()
        puntos = resultado.pose_landmarks[0]
        return np.array(
            [[p.x, p.y, p.z, 1.0 if p.visibility is None else p.visibility] for p in puntos],
            dtype=np.float32,
        )

    def cerrar(self) -> None:
        self._detector.close()


def dibujar_esqueleto(frame: np.ndarray, esqueleto: np.ndarray, color=(0, 220, 0)) -> None:
    """Dibuja el esqueleto sobre el frame (en el mismo arreglo)."""
    if np.isnan(esqueleto[0, 0]):
        return
    alto, ancho = frame.shape[:2]
    pts = [(int(x * ancho), int(y * alto)) for x, y in esqueleto[:, :2]]
    for a, b in CONEXIONES:
        if esqueleto[a, 3] > 0.5 and esqueleto[b, 3] > 0.5:
            cv2.line(frame, pts[a], pts[b], color, 2)
    for i in {i for c in CONEXIONES for i in c}:
        if esqueleto[i, 3] > 0.5:
            cv2.circle(frame, pts[i], 3, (255, 255, 255), -1)
