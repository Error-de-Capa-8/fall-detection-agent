"""Importa una carpeta de videos ya grabados, organizada por clase.

    data-video/
        caida/       videos con caída
        no caida/    videos sin caída (sentarse, acostarse, caminar...)

Para cada video:
  1. Extrae el esqueleto con MediaPipe (igual que extraer_esqueletos.py) y lo guarda
     en data/processed/esqueletos_carpeta/. Es el paso lento; si se interrumpe, al
     volver a correrlo sigue donde iba.
  2. Si es un video largo de caída, busca de forma automática el momento de la caída.
  3. Agrupa los videos por escena (mismo fondo) para validar sin hacer trampa.
  4. Reserva algunas escenas completas para la prueba final.

El resultado es data/videos_carpeta.csv, una fila por video. Se puede abrir en Excel:
la columna `usar` (1/0) decide qué videos entran al entrenamiento.

Uso:
    python scripts/importar_carpeta.py --carpeta data-video
    python scripts/importar_carpeta.py --carpeta data-video --procesos 4 --prueba 0.15
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import _raiz  # noqa: F401

from src.config import CONFIG, RAIZ, RUTA_MODELO_POSE
from src.ml.carpeta import (
    COLUMNAS_LISTA,
    agrupar_escenas,
    buscar_caida,
    elegir_prueba,
    splits_mezclados,
    firma_escena,
    listar_videos,
    nombre_esqueleto,
)
from src.vision.camara import redimensionar
from src.vision.pose import DetectorPose, asegurar_modelo_pose

DIR_ESQ_CARPETA = RAIZ / "data" / "processed" / "esqueletos_carpeta"
RUTA_LISTA = RAIZ / "data" / "videos_carpeta.csv"
N_FIRMAS = 6  # frames que se promedian para reconocer la escena


def extraer_video(ruta_video: str, ruta_salida: str) -> str:
    """Esqueletos (a ~FPS_OBJETIVO, como en vivo) + firma de la escena. Devuelve un mensaje."""
    cap = cv2.VideoCapture(ruta_video)
    if not cap.isOpened():
        return f"no se pudo abrir {ruta_video}"
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not np.isfinite(fps) or fps <= 1 or fps > 240:
        fps = 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cada = max(1, round(fps / CONFIG.fps_objetivo))
    marcas_firma = set(np.linspace(0, max(total - 1, 0), N_FIRMAS).astype(int)) if total else {0}
    pose = DetectorPose(RUTA_MODELO_POSE)  # uno por video: el modo VIDEO exige tiempos crecientes
    tiempos, esqueletos, firmas, forma, i = [], [], [], None, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % cada == 0 or i in marcas_firma:
            pequeno = redimensionar(frame, CONFIG.ancho_proceso)
            if i in marcas_firma:
                gris = cv2.cvtColor(pequeno, cv2.COLOR_BGR2GRAY)
                firmas.append(cv2.resize(gris, (32, 18), interpolation=cv2.INTER_AREA))
            if i % cada == 0:
                forma = pequeno.shape[:2]
                t = i / fps
                tiempos.append(t)
                esqueletos.append(pose.procesar(pequeno, t))
        i += 1
    cap.release()
    pose.cerrar()
    if not tiempos:
        return f"no se pudo leer {ruta_video}"
    np.savez_compressed(
        ruta_salida, t=np.array(tiempos), esqueletos=np.stack(esqueletos),
        alto=forma[0], ancho=forma[1], fps=fps, duracion=i / fps,
        firma=firma_escena(firmas) if firmas else np.zeros(32 * 18),
    )
    return ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--carpeta", default="data-video", help="carpeta con una subcarpeta por clase")
    parser.add_argument("--procesos", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                        help="videos que se procesan a la vez")
    parser.add_argument("--prueba", type=float, default=0.15,
                        help="fracción de videos (por escenas completas) reservada para la prueba final")
    parser.add_argument("--parecido-escena", type=float, default=0.85,
                        help="qué tan parecido debe ser el fondo para considerar la misma escena (0-1); "
                             "más bajo = escenas más grandes = menos riesgo de fuga entre entrenamiento y prueba")
    parser.add_argument("--rehacer-split", action="store_true",
                        help="volver a sortear qué escenas van a prueba")
    parser.add_argument("--limite", type=int, default=0, help="procesar solo N videos (para probar)")
    args = parser.parse_args()

    carpeta = Path(args.carpeta)
    if not carpeta.is_absolute():
        carpeta = (Path.cwd() / carpeta).resolve()
    if not carpeta.is_dir():
        raise SystemExit(f"No existe la carpeta {carpeta}")
    videos = listar_videos(carpeta)
    if args.limite:
        videos = videos[: args.limite]
    if not videos:
        raise SystemExit(f"No hay videos en las subcarpetas de {carpeta}")
    clases = pd.Series([c for _, c, _ in videos]).value_counts()
    print(f"{len(videos)} videos en {carpeta}:")
    for clase, n in clases.items():
        tipo = "caída" if any(e for _, c, e in videos if c == clase) else "sin caída"
        print(f"  {clase!r}: {n} videos -> {tipo}")

    # 1. Esqueletos (en paralelo; los que ya existen no se repiten)
    asegurar_modelo_pose(RUTA_MODELO_POSE)
    DIR_ESQ_CARPETA.mkdir(parents=True, exist_ok=True)
    (DIR_ESQ_CARPETA / ".gitignore").write_text("*\n", encoding="utf-8")  # pesan mucho: no van a Git
    pendientes = [(v, DIR_ESQ_CARPETA / nombre_esqueleto(v)) for v, _, _ in videos]
    pendientes = [(v, s) for v, s in pendientes if not s.exists()]
    if pendientes:
        print(f"\nExtrayendo esqueletos de {len(pendientes)} videos con {args.procesos} procesos "
              "(el paso más lento; si lo interrumpe, sigue donde iba)...")
        inicio = time.time()
        with ProcessPoolExecutor(max_workers=args.procesos) as ex:
            tareas = {ex.submit(extraer_video, str(carpeta / v), str(s)): v for v, s in pendientes}
            for k, tarea in enumerate(as_completed(tareas), 1):
                error = tarea.result()
                if error:
                    print(f"  {tareas[tarea]}: {error}")
                if k % 25 == 0 or k == len(tareas):
                    trans = time.time() - inicio
                    resta = trans / k * (len(tareas) - k)
                    print(f"  {k}/{len(tareas)} videos · faltan ~{resta / 60:.0f} min")

    # 2. Una fila por video
    filas, firmas = [], []
    for video, clase, etiqueta in videos:
        ruta = DIR_ESQ_CARPETA / nombre_esqueleto(video)
        if not ruta.exists():
            continue
        d = np.load(ruta)
        t, esq = d["t"], d["esqueletos"]
        aspecto = float(d["ancho"]) / float(d["alto"])
        duracion = float(d["duracion"]) if "duracion" in d else float(t[-1])
        corto = int(duracion < CONFIG.ventana_s + 0.5)
        caida = buscar_caida(t, esq) if etiqueta == 1 else None
        filas.append({
            "video": video, "clase": clase, "etiqueta": etiqueta, "escena": "",
            "duracion_s": round(duracion, 2),
            "ancho": int(d["ancho"]), "alto": int(d["alto"]), "fps": round(float(d["fps"]), 2),
            "deteccion_pct": round(float(np.mean(~np.isnan(esq[:, 0, 0]))) * 100, 1),
            "corto": corto,
            "caida_inicio_s": caida[0] if caida else np.nan,
            "caida_fin_s": caida[1] if caida else np.nan,
            "descenso": caida[2] if caida else np.nan,
            "revisado": 0, "usar": 1, "split": "entrenamiento",
        })
        firmas.append(d["firma"])
    lista = pd.DataFrame(filas)

    # 3. Escenas
    resol = [f"{a}x{b}" for a, b in zip(lista["ancho"], lista["alto"])]
    grupos = agrupar_escenas(np.stack(firmas), resol, args.parecido_escena)
    lista["escena"] = [f"escena_{g:03d}" for g in grupos]

    # Lo que se cambió a mano en una corrida anterior se conserva
    anterior = pd.read_csv(RUTA_LISTA) if RUTA_LISTA.exists() else None
    if anterior is not None:
        previo = anterior.set_index("video")
        for i, fila in lista.iterrows():
            if fila["video"] not in previo.index:
                continue
            p = previo.loc[fila["video"]]
            lista.at[i, "usar"] = int(p["usar"])
            if int(p.get("revisado", 0)) == 1:
                lista.at[i, "revisado"] = 1
                lista.at[i, "caida_inicio_s"] = p["caida_inicio_s"]
                lista.at[i, "caida_fin_s"] = p["caida_fin_s"]
            if not args.rehacer_split:
                lista.at[i, "split"] = p["split"]

    # 4. Prueba final por escenas completas
    rehacer = anterior is None or args.rehacer_split
    if not rehacer:
        mezcladas = splits_mezclados(lista)
        if mezcladas:
            # Las escenas se recalculan en cada corrida; si una quedó con videos de entrenamiento
            # y de prueba, la prueba ya no es independiente: se vuelve a sortear.
            print(f"\nAviso: {len(mezcladas)} escenas quedaron con videos de entrenamiento y de prueba "
                  f"(ej. {mezcladas[:3]}). Se vuelve a sortear la prueba por escenas completas.")
            rehacer = True
    if rehacer:
        lista["split"] = elegir_prueba(lista, args.prueba, CONFIG.semilla)
    assert not splits_mezclados(lista), "una escena quedó en entrenamiento y en prueba"

    lista = lista[COLUMNAS_LISTA + ["descenso"]]
    RUTA_LISTA.parent.mkdir(parents=True, exist_ok=True)
    lista.to_csv(RUTA_LISTA, index=False, encoding="utf-8-sig")  # utf-8-sig: Excel muestra bien las tildes

    print(f"\nGuardado {RUTA_LISTA}")
    print(pd.crosstab([lista["split"]], lista["clase"]).to_string())
    tam = lista["escena"].value_counts()
    print(f"\nEscenas: {lista['escena'].nunique()} (la más grande tiene {tam.iloc[0]} videos, "
          f"{tam.iloc[0] / len(lista):.0%}) · clips cortos: {int(lista['corto'].sum())} · "
          f"videos largos: {int((lista['corto'] == 0).sum())}")
    prueba = lista[lista["split"] == "prueba"]
    print(f"Prueba: {len(prueba)} videos en {prueba['escena'].nunique()} escenas · "
          f"videos largos en prueba: {int((prueba['corto'] == 0).sum())}")
    baja = lista[lista["deteccion_pct"] < 50]
    if len(baja):
        print(f"{len(baja)} videos con persona detectada en menos del 50 % de los frames "
              "(construir_dataset_carpeta.py los excluye por defecto).")
    largos_caida = lista[(lista["etiqueta"] == 1) & (lista["corto"] == 0)]
    dudosos = largos_caida[largos_caida["caida_inicio_s"].isna() | (largos_caida["descenso"] < 0.15)]
    print(f"{len(largos_caida)} videos largos de caída con el momento marcado automáticamente; "
          f"{len(dudosos)} dudosos.")
    print("Revíselos con: python scripts/revisar_caidas.py --carpeta " + args.carpeta)


if __name__ == "__main__":
    main()
