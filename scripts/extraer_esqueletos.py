"""Paso 1 del entrenamiento: extrae el esqueleto de cada video con MediaPipe.

Se hace una sola vez por video y se guarda en data/processed/esqueletos/*.npz,
para no repetir este paso (el más lento) en cada experimento.

Uso: python scripts/extraer_esqueletos.py [--forzar]
"""
import argparse

import cv2
import numpy as np

import _raiz  # noqa: F401

from src.config import CONFIG, DIR_ESQUELETOS, DIR_VIDEOS, RUTA_ETIQUETAS, RUTA_MODELO_POSE
from src.ml.ventanas import leer_etiquetas
from src.vision.camara import redimensionar
from src.vision.pose import DetectorPose


def extraer(ruta_video, ruta_salida) -> None:
    cap = cv2.VideoCapture(str(ruta_video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cada = max(1, round(fps / CONFIG.fps_objetivo))  # se analiza a ~FPS_OBJETIVO, igual que en vivo
    # grabar_video.py guarda el tiempo real de cada frame junto al video; si existe, se usa ese.
    ruta_tiempos = ruta_video.with_suffix(".tiempos.npy")
    tiempos_reales = np.load(ruta_tiempos) if ruta_tiempos.exists() else None
    pose = DetectorPose(RUTA_MODELO_POSE)  # uno nuevo por video: el modo VIDEO exige tiempos crecientes
    tiempos, esqueletos, i, forma = [], [], 0, None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % cada == 0:
            frame = redimensionar(frame, CONFIG.ancho_proceso)
            forma = frame.shape[:2]
            t = float(tiempos_reales[i]) if tiempos_reales is not None and i < len(tiempos_reales) else i / fps
            tiempos.append(t)
            esqueletos.append(pose.procesar(frame, t))
        i += 1
    cap.release()
    pose.cerrar()
    if not tiempos:
        print(f"  {ruta_video.name}: no se pudo leer")
        return
    esq = np.stack(esqueletos)
    np.savez_compressed(
        ruta_salida, t=np.array(tiempos), esqueletos=esq, alto=forma[0], ancho=forma[1], fps=fps
    )
    detectado = np.mean(~np.isnan(esq[:, 0, 0])) * 100
    print(f"  {ruta_video.name}: {len(tiempos)} frames, persona detectada en {detectado:.0f} %")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--forzar", action="store_true", help="volver a extraer aunque ya exista")
    args = parser.parse_args()

    etiquetas = leer_etiquetas(RUTA_ETIQUETAS)
    DIR_ESQUELETOS.mkdir(parents=True, exist_ok=True)
    for video in etiquetas["video"].unique():
        ruta = DIR_VIDEOS / video
        salida = DIR_ESQUELETOS / f"{ruta.stem}.npz"
        if salida.exists() and not args.forzar:
            continue  # ya extraído (incluye los de OmniFall, que no están en DIR_VIDEOS)
        if not ruta.exists():
            print(f"  {video}: no está en {DIR_VIDEOS}, se omite")
            continue
        extraer(ruta, salida)
    print("Listo.")


if __name__ == "__main__":
    main()
