"""Paso 2 del entrenamiento: convierte los esqueletos en una tabla de ventanas.

Cada fila es una ventana de VENTANA_S segundos con sus variables cinemáticas,
su etiqueta (1 = caída, 0 = normal), el video, la persona y el split.

Uso: python scripts/construir_dataset.py
"""
import numpy as np
import pandas as pd

import _raiz  # noqa: F401

from src.config import CONFIG, DIR_ESQUELETOS, RUTA_ETIQUETAS, RUTA_VENTANAS
from src.ml.ventanas import caidas_de, leer_etiquetas, ventanas_de_video


def main() -> None:
    etiquetas = leer_etiquetas(RUTA_ETIQUETAS)
    filas = []
    for video, grupo in etiquetas.groupby("video"):
        ruta = DIR_ESQUELETOS / f"{video.rsplit('.', 1)[0]}.npz"
        if not ruta.exists():
            print(f"  {video}: falta el esqueleto, corra scripts/extraer_esqueletos.py")
            continue
        datos = np.load(ruta)
        aspecto = float(datos["ancho"]) / float(datos["alto"])
        nuevas = ventanas_de_video(
            datos["t"], datos["esqueletos"], aspecto, caidas_de(grupo),
            CONFIG.ventana_s, CONFIG.post_s, CONFIG.paso_s,
        )
        for f in nuevas:
            f.update(video=video, persona=grupo["persona"].iloc[0], split=grupo["split"].iloc[0])
        filas.extend(nuevas)

    if not filas:
        raise SystemExit("No se generó ninguna ventana. Revise los videos y las etiquetas.")
    df = pd.DataFrame(filas)
    RUTA_VENTANAS.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RUTA_VENTANAS, index=False)
    print(f"Guardado {RUTA_VENTANAS} con {len(df)} ventanas.\n")
    resumen = df.groupby(["split", "etiqueta"]).size().unstack(fill_value=0)
    resumen.columns = ["normal (0)" if c == 0 else "caída (1)" for c in resumen.columns]
    print(resumen.to_string())
    print(f"\nPersonas: {df['persona'].nunique()} · videos: {df['video'].nunique()}")


if __name__ == "__main__":
    main()
