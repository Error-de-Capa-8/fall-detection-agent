"""Revisa (y corrige) el momento de la caída en los videos importados.

importar_carpeta.py marca la caída de forma automática en los videos largos. Este
script muestra cada video con esas marcas para confirmarlas o corregirlas.
Los clips cortos no necesitan marcas: el clip completo es la caída.

Teclas:
    ESPACIO     pausa / reproduce
    A / D       retrocede / avanza (un frame si está en pausa)
    I           marca el INICIO de la caída en el instante actual
    F           marca el FIN de la caída (cuando ya está en el suelo)
    ENTER o G   guarda las marcas y pasa al siguiente video
    X           excluye el video (usar = 0) y pasa al siguiente
    N / B       siguiente / anterior sin guardar
    Q           salir (lo revisado ya quedó guardado)

Uso:
    python scripts/revisar_caidas.py --carpeta data-video
    python scripts/revisar_caidas.py --carpeta data-video --solo-dudosos
    python scripts/revisar_caidas.py --carpeta data-video --todos   # también los ya revisados
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import _raiz  # noqa: F401

from src.config import RAIZ
from src.vision.camara import redimensionar

RUTA_LISTA = RAIZ / "data" / "videos_carpeta.csv"
VENTANA = "Revisar caidas  (I inicio, F fin, ENTER guardar, X excluir, Q salir)"


def cargar_frames(ruta: Path, ancho: int = 720) -> tuple[list[np.ndarray], float]:
    cap = cv2.VideoCapture(str(ruta))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not np.isfinite(fps) or fps <= 1 or fps > 240:
        fps = 30.0
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(redimensionar(frame, ancho))
    cap.release()
    return frames, fps


def dibujar(frame: np.ndarray, t: float, dur: float, ini, fin, titulo: str, pausa: bool) -> np.ndarray:
    img = frame.copy()
    alto, ancho = img.shape[:2]
    barra_y = alto - 30
    cv2.rectangle(img, (0, barra_y - 10), (ancho, alto), (30, 30, 30), -1)

    def x_de(s):
        return int(10 + (ancho - 20) * min(max(s / max(dur, 1e-3), 0), 1))

    cv2.line(img, (10, barra_y + 5), (ancho - 10, barra_y + 5), (120, 120, 120), 2)
    if ini is not None and fin is not None:
        cv2.rectangle(img, (x_de(ini), barra_y - 3), (x_de(fin), barra_y + 13), (0, 0, 220), -1)
    for s, color in ((ini, (0, 200, 255)), (fin, (0, 0, 255))):
        if s is not None:
            cv2.line(img, (x_de(s), barra_y - 8), (x_de(s), barra_y + 18), color, 2)
    cv2.circle(img, (x_de(t), barra_y + 5), 6, (255, 255, 255), -1)

    en_caida = ini is not None and fin is not None and ini <= t <= fin
    txt_marcas = f"inicio {ini:.2f}s  fin {fin:.2f}s" if ini is not None and fin is not None else "sin marcas"
    lineas = [titulo, f"{t:5.2f} / {dur:.2f} s   {txt_marcas}{'   [PAUSA]' if pausa else ''}"]
    for k, linea in enumerate(lineas):
        cv2.putText(img, linea, (10, 25 + 25 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(img, linea, (10, 25 + 25 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    if en_caida:
        cv2.rectangle(img, (0, 0), (ancho - 1, alto - 1), (0, 0, 255), 4)
    return img


def revisar_video(ruta: Path, ini, fin, titulo: str):
    """Devuelve ('guardar', ini, fin) | ('excluir',) | ('siguiente',) | ('anterior',) | ('salir',)."""
    frames, fps = cargar_frames(ruta)
    if not frames:
        print(f"  no se pudo leer {ruta}")
        return ("siguiente",)
    dur = len(frames) / fps
    i, pausa = 0, False
    if ini is not None:  # empieza 1,5 s antes de la caída marcada
        i = max(0, int((ini - 1.5) * fps))
    espera = max(1, int(1000 / fps))
    while True:
        t = i / fps
        cv2.imshow(VENTANA, dibujar(frames[i], t, dur, ini, fin, titulo, pausa))
        tecla = cv2.waitKey(0 if pausa else espera) & 0xFF
        if tecla == 255:  # sin tecla: avanza (y vuelve a empezar al final)
            i = (i + 1) % len(frames)
            continue
        c = chr(tecla).lower() if tecla < 128 else ""
        if c == " ":
            pausa = not pausa
        elif c == "a":
            i = max(0, i - (1 if pausa else int(fps)))
        elif c == "d":
            i = min(len(frames) - 1, i + (1 if pausa else int(fps)))
        elif c == "i":
            ini = round(t, 2)
            if fin is not None and fin <= ini:
                fin = None
        elif c == "f":
            fin = round(t, 2)
            if ini is not None and ini >= fin:
                ini = max(0.0, round(fin - 0.5, 2))
        elif tecla in (13, 10) or c == "g":
            if ini is None or fin is None:
                print("  faltan marcas: use I y F antes de guardar")
                continue
            return ("guardar", ini, fin)
        elif c == "x":
            return ("excluir",)
        elif c == "n":
            return ("siguiente",)
        elif c == "b":
            return ("anterior",)
        elif c == "q" or tecla == 27:
            return ("salir",)
        if not pausa and c not in ("a", "d"):
            i = (i + 1) % len(frames)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--carpeta", default="data-video", help="la misma carpeta que en importar_carpeta.py")
    parser.add_argument("--todos", action="store_true", help="incluir los videos ya revisados")
    parser.add_argument("--solo-dudosos", action="store_true",
                        help="solo los que no tienen marca o tienen un descenso pequeño")
    parser.add_argument("--incluir-cortos", action="store_true", help="incluir también los clips cortos")
    args = parser.parse_args()

    if not RUTA_LISTA.exists():
        raise SystemExit(f"No existe {RUTA_LISTA}. Corra primero scripts/importar_carpeta.py")
    carpeta = Path(args.carpeta).resolve()
    lista = pd.read_csv(RUTA_LISTA, encoding="utf-8-sig")
    pendientes = lista[(lista["etiqueta"] == 1) & (lista["usar"] == 1)]
    if not args.incluir_cortos:
        pendientes = pendientes[pendientes["corto"] == 0]
    if not args.todos:
        pendientes = pendientes[pendientes["revisado"] != 1]
    if args.solo_dudosos:
        dudoso = pendientes["caida_inicio_s"].isna() | (pendientes.get("descenso", 1) < 0.15)
        pendientes = pendientes[dudoso]
    indices = list(pendientes.index)
    if not indices:
        print("No hay videos pendientes de revisar.")
        return
    print(f"{len(indices)} videos por revisar. Las marcas se guardan en {RUTA_LISTA} al pulsar ENTER.")

    k = 0
    while 0 <= k < len(indices):
        idx = indices[k]
        fila = lista.loc[idx]
        ini = None if pd.isna(fila["caida_inicio_s"]) else float(fila["caida_inicio_s"])
        fin = None if pd.isna(fila["caida_fin_s"]) else float(fila["caida_fin_s"])
        titulo = f"[{k + 1}/{len(indices)}] {fila['video']}"
        resultado = revisar_video(carpeta / fila["video"], ini, fin, titulo)
        if resultado[0] == "guardar":
            lista.loc[idx, ["caida_inicio_s", "caida_fin_s", "revisado"]] = [resultado[1], resultado[2], 1]
            lista.to_csv(RUTA_LISTA, index=False, encoding="utf-8-sig")
            k += 1
        elif resultado[0] == "excluir":
            lista.loc[idx, ["usar", "revisado"]] = [0, 1]
            lista.to_csv(RUTA_LISTA, index=False, encoding="utf-8-sig")
            k += 1
        elif resultado[0] == "siguiente":
            k += 1
        elif resultado[0] == "anterior":
            k = max(0, k - 1)
        else:
            break
    cv2.destroyAllWindows()
    revisados = int((lista["revisado"] == 1).sum())
    print(f"Listo. Videos revisados en total: {revisados}. Siguiente paso: "
          "python scripts/construir_dataset_carpeta.py")


if __name__ == "__main__":
    main()
