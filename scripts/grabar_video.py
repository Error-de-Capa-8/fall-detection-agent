"""Graba videos de entrenamiento con el celular y marca las caídas con el teclado.

Mientras graba:
    I   marca el INICIO de una caída (cuando la persona empieza a caer)
    F   marca el FIN de la caída (cuando la persona ya está en el suelo)
    Q   termina la grabación

El video queda en data/raw/videos/ y sus etiquetas se agregan a data/etiquetas.csv.
Si el video no tiene caídas (sentarse, acostarse, agacharse...), simplemente no marque nada.

Uso:
    python scripts/grabar_video.py --persona ana --actividad caida
    python scripts/grabar_video.py --persona ana --actividad sentarse
    python scripts/grabar_video.py --persona luis --actividad caida --prueba   # para la prueba final
"""
import argparse
import csv
import sys
import time
from datetime import datetime

import cv2

import _raiz  # noqa: F401

from src.config import CONFIG, DIR_VIDEOS, RUTA_ETIQUETAS
from src.ml.ventanas import COLUMNAS_ETIQUETAS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--persona", required=True, help="quién aparece en el video (sin espacios)")
    parser.add_argument("--actividad", required=True, help="caida, sentarse, acostarse, agacharse, caminar...")
    parser.add_argument("--prueba", action="store_true", help="reservar el video para la prueba final")
    parser.add_argument("--camara", type=int, default=CONFIG.camara_indice)
    args = parser.parse_args()

    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(args.camara, backend)
    if not cap.isOpened():
        raise SystemExit(f"No se pudo abrir la cámara {args.camara}. Revise DroidCam.")

    # Mide los fps reales de la cámara para que los tiempos marcados coincidan con el video.
    print("Midiendo la cámara...")
    t0, n = time.monotonic(), 0
    while n < 30:
        ok, frame = cap.read()
        if ok:
            n += 1
    fps = n / (time.monotonic() - t0)
    alto, ancho = frame.shape[:2]

    DIR_VIDEOS.mkdir(parents=True, exist_ok=True)
    nombre = f"{args.persona}_{args.actividad}_{datetime.now():%Y%m%d_%H%M%S}.mp4"
    escritor = cv2.VideoWriter(str(DIR_VIDEOS / nombre), cv2.VideoWriter_fourcc(*"mp4v"), fps, (ancho, alto))

    caidas, inicio, escritos = [], None, 0
    print(f"Grabando {nombre} a {fps:.1f} fps. I = inicio de caída, F = fin, Q = terminar.")
    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        escritor.write(frame)
        escritos += 1
        t_video = escritos / fps

        vista = frame.copy()
        cv2.circle(vista, (20, 20), 8, (0, 0, 255), -1)
        cv2.putText(vista, f"GRABANDO {t_video:5.1f} s  caidas: {len(caidas)}", (36, 27),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        if inicio is not None:
            cv2.putText(vista, "CAIDA EN CURSO (F para marcar el fin)", (10, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.putText(vista, "I: inicio caida  F: fin caida  Q: terminar", (10, alto - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow("Grabacion", vista)

        tecla = cv2.waitKey(1) & 0xFF
        if tecla == ord("i"):
            inicio = t_video
        elif tecla == ord("f") and inicio is not None:
            caidas.append((round(inicio, 2), round(t_video, 2)))
            inicio = None
        elif tecla == ord("q"):
            break

    escritor.release()
    cap.release()
    cv2.destroyAllWindows()

    nuevo = not RUTA_ETIQUETAS.exists()
    RUTA_ETIQUETAS.parent.mkdir(parents=True, exist_ok=True)
    split = "prueba" if args.prueba else "entrenamiento"
    with open(RUTA_ETIQUETAS, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if nuevo:
            w.writerow(COLUMNAS_ETIQUETAS)
        for ini, fin in caidas or [("", "")]:
            w.writerow([nombre, args.persona, ini, fin, split])
    print(f"Guardado {nombre} ({escritos / fps:.1f} s) con {len(caidas)} caída(s) marcadas en {RUTA_ETIQUETAS}.")


if __name__ == "__main__":
    main()
