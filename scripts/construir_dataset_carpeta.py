"""Construye la tabla de ventanas con una SELECCIÓN de los videos importados.

Toma data/videos_carpeta.csv (lo crea importar_carpeta.py), aplica los filtros
que se pidan y escribe data/processed/ventanas.csv, la misma tabla que usan
entrenar.py y evaluar_prueba.py. Por eso, después de este script, se entrena
igual que siempre:

    python scripts/construir_dataset_carpeta.py [filtros]
    python scripts/entrenar.py --curva-aprendizaje

Formas de elegir los videos (se pueden combinar):
  * Columna `usar` de data/videos_carpeta.csv: 0 = no se usa (se edita en Excel).
  * --lista seleccion.txt: solo los videos de ese archivo, uno por línea,
    con la ruta como aparece en la columna `video` (ej. caida/1  (5).mp4).
  * --clases, --escenas, --excluir-escenas, --solo-cortos, --solo-largos.
  * --max-por-clase N: como mucho N videos por clase, elegidos al azar (semilla fija).

Uso:
    python scripts/construir_dataset_carpeta.py
    python scripts/construir_dataset_carpeta.py --max-por-clase 300
    python scripts/construir_dataset_carpeta.py --lista mis_videos.txt
    python scripts/construir_dataset_carpeta.py --sumar-grabados   # + videos de data/etiquetas.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import _raiz  # noqa: F401

from src.config import CONFIG, DIR_ESQUELETOS, RAIZ, RUTA_ETIQUETAS, RUTA_VENTANAS
from src.ml.carpeta import nombre_esqueleto, ventanas_de_fila
from src.ml.ventanas import caidas_de, leer_etiquetas, ventanas_de_video

DIR_ESQ_CARPETA = RAIZ / "data" / "processed" / "esqueletos_carpeta"
RUTA_LISTA = RAIZ / "data" / "videos_carpeta.csv"
RUTA_SELECCION = RAIZ / "data" / "processed" / "seleccion_videos.csv"


def seleccionar(lista: pd.DataFrame, args) -> pd.DataFrame:
    sel = lista[lista["usar"].fillna(1).astype(int) == 1]
    if args.lista:
        nombres = [
            linea.strip().replace("\\", "/")
            for linea in Path(args.lista).read_text(encoding="utf-8-sig").splitlines()
            if linea.strip() and not linea.strip().startswith("#")
        ]
        faltan = set(nombres) - set(lista["video"])
        if faltan:
            print(f"Aviso: {len(faltan)} videos de {args.lista} no están en {RUTA_LISTA.name}, "
                  f"por ejemplo {sorted(faltan)[:3]}")
        sel = sel[sel["video"].isin(nombres)]
    if args.clases:
        sel = sel[sel["clase"].isin(args.clases)]
    if args.escenas:
        sel = sel[sel["escena"].isin(args.escenas)]
    if args.excluir_escenas:
        sel = sel[~sel["escena"].isin(args.excluir_escenas)]
    if args.solo_cortos:
        sel = sel[sel["corto"] == 1]
    if args.solo_largos:
        sel = sel[sel["corto"] == 0]
    sel = sel[sel["deteccion_pct"] >= args.min_deteccion]
    if args.solo_revisados:  # los videos largos de caída necesitan marcas revisadas a mano
        largo_caida = (sel["etiqueta"] == 1) & (sel["corto"] == 0)
        sel = sel[~largo_caida | (sel["revisado"] == 1)]
    if args.max_por_clase:
        partes = []
        for _, g in sel.groupby("clase"):
            n = min(args.max_por_clase, len(g))
            partes.append(g.sample(n=n, random_state=CONFIG.semilla))
        sel = pd.concat(partes) if partes else sel.iloc[:0]
    return sel.sort_values("video")


def ventanas_grabados() -> list[dict]:
    """Las ventanas del flujo original (data/etiquetas.csv), igual que construir_dataset.py."""
    if not RUTA_ETIQUETAS.exists():
        print(f"Aviso: no existe {RUTA_ETIQUETAS}; --sumar-grabados no agrega nada.")
        return []
    filas = []
    for video, grupo in leer_etiquetas(RUTA_ETIQUETAS).groupby("video"):
        ruta = DIR_ESQUELETOS / f"{video.rsplit('.', 1)[0]}.npz"
        if not ruta.exists():
            print(f"  {video}: falta el esqueleto, corra scripts/extraer_esqueletos.py")
            continue
        d = np.load(ruta)
        nuevas = ventanas_de_video(
            d["t"], d["esqueletos"], float(d["ancho"]) / float(d["alto"]), caidas_de(grupo),
            CONFIG.ventana_s, CONFIG.post_s, CONFIG.paso_s,
        )
        for f in nuevas:
            f.update(video=video, persona=grupo["persona"].iloc[0], split=grupo["split"].iloc[0],
                     origen="grabados")
        filas.extend(nuevas)
    return filas


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lista", help="archivo .txt con los videos a usar, uno por línea")
    parser.add_argument("--clases", nargs="+", help='subcarpetas a usar, ej. --clases caida "no caida"')
    parser.add_argument("--escenas", nargs="+", help="usar solo estas escenas")
    parser.add_argument("--excluir-escenas", nargs="+", help="no usar estas escenas")
    parser.add_argument("--solo-cortos", action="store_true", help="solo clips cortos")
    parser.add_argument("--solo-largos", action="store_true", help="solo videos largos")
    parser.add_argument("--max-por-clase", type=int, default=0, help="como mucho N videos por clase")
    parser.add_argument("--min-deteccion", type=float, default=50,
                        help="excluir videos con persona detectada en menos de este %% de frames")
    parser.add_argument("--solo-revisados", action="store_true",
                        help="en videos largos de caída, usar solo los revisados con revisar_caidas.py")
    parser.add_argument("--sumar-grabados", action="store_true",
                        help="agregar también los videos de data/etiquetas.csv (flujo original)")
    args = parser.parse_args()

    if not RUTA_LISTA.exists():
        raise SystemExit(f"No existe {RUTA_LISTA}. Corra primero scripts/importar_carpeta.py")
    lista = pd.read_csv(RUTA_LISTA, encoding="utf-8-sig")
    sel = seleccionar(lista, args)
    if sel.empty:
        raise SystemExit("Ningún video cumple los filtros.")

    filas, sin_ventanas = [], []
    for _, fila in sel.iterrows():
        ruta = DIR_ESQ_CARPETA / nombre_esqueleto(fila["video"])
        if not ruta.exists():
            sin_ventanas.append(fila["video"])
            continue
        nuevas = ventanas_de_fila(fila, np.load(ruta), CONFIG.ventana_s, CONFIG.post_s, CONFIG.paso_s)
        if fila["etiqueta"] == 1 and not any(f["etiqueta"] == 1 for f in nuevas):
            sin_ventanas.append(fila["video"])  # caída sin ninguna ventana positiva
        for f in nuevas:
            f.update(video=fila["video"], persona=fila["escena"], split=fila["split"], origen="carpeta")
        filas.extend(nuevas)
    if args.sumar_grabados:
        filas.extend(ventanas_grabados())
    if not filas:
        raise SystemExit("No se generó ninguna ventana. Revise los videos y la selección.")

    df = pd.DataFrame(filas)
    RUTA_VENTANAS.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RUTA_VENTANAS, index=False)
    sel.to_csv(RUTA_SELECCION, index=False, encoding="utf-8-sig")

    print(f"Videos elegidos: {len(sel)} de {len(lista)} "
          f"({', '.join(f'{c}: {n}' for c, n in sel['clase'].value_counts().items())})")
    if sin_ventanas:
        print(f"{len(sin_ventanas)} videos de caída no aportaron ninguna ventana de caída "
              f"(sin esqueleto, sin momento marcado o caída pegada al final). Ej.: {sin_ventanas[:3]}")
    print(f"Guardado {RUTA_VENTANAS} con {len(df)} ventanas.\n")
    resumen = df.groupby(["split", "etiqueta"]).size().unstack(fill_value=0)
    resumen.columns = ["normal (0)" if c == 0 else "caída (1)" for c in resumen.columns]
    print(resumen.to_string())
    print(f"\nEscenas/personas: {df['persona'].nunique()} · videos: {df['video'].nunique()}")
    print(f"Lista de videos usados en {RUTA_SELECCION}")
    print("\nSiguiente paso: python scripts/entrenar.py --curva-aprendizaje")


if __name__ == "__main__":
    main()
