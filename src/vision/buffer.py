"""Buffer circular de video y exportación del clip .mp4.

El buffer guarda los últimos segundos en JPEG comprimido para ocupar pocos MB
de RAM. Cuando se detecta una posible caída se congela una copia y se siguen
grabando unos segundos más, para que el clip contenga la caída aunque la
verificación por voz tarde.
"""
from __future__ import annotations

import subprocess
from collections import deque
from pathlib import Path

import cv2
import numpy as np

Frame = tuple[float, bytes]  # (marca de tiempo, imagen JPEG)


def _a_jpeg(frame: np.ndarray, calidad: int) -> bytes:
    ok, datos = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, calidad])
    if not ok:
        raise RuntimeError("No se pudo comprimir el frame en JPEG")
    return datos.tobytes()


class BufferVideo:
    """Guarda los últimos `segundos` de video."""

    def __init__(self, segundos: float, calidad_jpeg: int = 70) -> None:
        self.segundos = segundos
        self.calidad = calidad_jpeg
        self._frames: deque[Frame] = deque()

    def agregar(self, t: float, frame: np.ndarray) -> None:
        self._frames.append((t, _a_jpeg(frame, self.calidad)))
        while self._frames and t - self._frames[0][0] > self.segundos:
            self._frames.popleft()

    def congelar(self) -> list[Frame]:
        """Copia de lo que hay en el buffer en este instante."""
        return list(self._frames)


class GrabacionEvento:
    """Clip de un evento: lo congelado del buffer más los segundos posteriores."""

    def __init__(self, previos: list[Frame], hasta_t: float, calidad_jpeg: int = 70) -> None:
        self.frames = list(previos)
        self.hasta_t = hasta_t
        self.calidad = calidad_jpeg

    @property
    def completa(self) -> bool:
        return bool(self.frames) and self.frames[-1][0] >= self.hasta_t

    def agregar(self, t: float, frame: np.ndarray) -> None:
        if t <= self.hasta_t:
            self.frames.append((t, _a_jpeg(frame, self.calidad)))


def exportar_mp4(frames: list[Frame], ruta: Path) -> Path:
    """Codifica los frames en H.264 (.mp4) para que se reproduzca en cualquier celular."""
    if len(frames) < 2:
        raise ValueError("No hay suficientes frames para exportar el clip")
    import imageio_ffmpeg  # trae su propio ffmpeg, no hay que instalarlo aparte

    imagenes = [cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR) for _, j in frames]
    alto, ancho = imagenes[0].shape[:2]
    duracion = frames[-1][0] - frames[0][0]
    fps = min(30.0, max(5.0, (len(frames) - 1) / duracion)) if duracion > 0 else 15.0

    ruta.parent.mkdir(parents=True, exist_ok=True)
    comando = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{ancho}x{alto}", "-r", f"{fps:.3f}",
        "-i", "-",
        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "28",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(ruta),
    ]
    proceso = subprocess.Popen(comando, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    for img in imagenes:
        if img.shape[:2] != (alto, ancho):
            img = cv2.resize(img, (ancho, alto))
        proceso.stdin.write(img.tobytes())
    proceso.stdin.close()
    if proceso.wait() != 0:
        raise RuntimeError(f"ffmpeg falló: {proceso.stderr.read().decode(errors='ignore')}")
    return ruta
