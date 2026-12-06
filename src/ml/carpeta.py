"""Entrenar con videos ya grabados que están organizados por carpetas.

Se espera una carpeta con una subcarpeta por clase, por ejemplo:

    data-video/
        caida/       videos donde la persona se cae
        no caida/    videos sin caída (sentarse, acostarse, caminar...)

La etiqueta de cada video sale del nombre de su carpeta. Este módulo agrega tres
cosas que el flujo de `data/etiquetas.csv` no necesita:

* Clips cortos: un video más corto que la ventana se convierte en UNA ventana
  con todos sus frames y la etiqueta de su carpeta.
* Momento de la caída: en los videos largos de caída se busca de forma
  automática cuándo baja la cadera más rápido. Se puede revisar a mano con
  scripts/revisar_caidas.py.
* Escenas: los nombres de los archivos no dicen quién aparece, así que los
  videos se agrupan por escena (mismo fondo y misma cámara). La escena hace las
  veces de «persona» en la validación cruzada.
"""
from __future__ import annotations

import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from src.ml.variables import NOMBRES_VARIABLES, variables_ventana
from src.ml.ventanas import ventanas_de_video
from src.vision.pose import HOMBRO_DER, HOMBRO_IZQ, NARIZ

EXTENSIONES_VIDEO = {".mp4", ".avi", ".mov", ".mkv", ".mpg", ".mpeg", ".wmv", ".m4v"}

COLUMNAS_LISTA = [
    "video",            # ruta relativa a la carpeta de videos, por ejemplo "caida/1 (5).mp4"
    "clase",            # nombre de la subcarpeta
    "etiqueta",         # 1 = caída, 0 = sin caída
    "escena",           # grupo para la validación por persona
    "duracion_s",
    "ancho", "alto", "fps",
    "deteccion_pct",    # % de frames con persona detectada
    "corto",            # 1 = clip más corto que la ventana: se usa como una sola ventana
    "caida_inicio_s", "caida_fin_s",
    "revisado",         # 1 = las marcas de la caída se revisaron a mano
    "usar",             # 1 = entra al entrenamiento; ponga 0 para excluir el video
    "split",            # entrenamiento | prueba
]


def normalizar(texto: str) -> str:
    """'No Caída' -> 'no caida' (sin tildes, minúsculas, espacios simples)."""
    sin_tildes = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    return " ".join(sin_tildes.lower().replace("_", " ").replace("-", " ").split())


def es_clase_caida(nombre_carpeta: str) -> bool:
    """'caida', 'Caídas', 'fall' -> True; 'no caida', 'sin caida', 'adl' -> False."""
    n = normalizar(nombre_carpeta)
    if n.startswith(("no ", "sin ", "not ", "non ")) or n in {"adl", "normal", "nofall", "no fall"}:
        return False
    return n.startswith(("caida", "fall"))


def listar_videos(carpeta: Path) -> list[tuple[str, str, int]]:
    """Devuelve (ruta relativa con '/', clase, etiqueta) de cada video, ordenado."""
    videos = []
    for sub in sorted(p for p in carpeta.iterdir() if p.is_dir()):
        etiqueta = 1 if es_clase_caida(sub.name) else 0
        for ruta in sorted(sub.rglob("*")):
            if ruta.is_file() and ruta.suffix.lower() in EXTENSIONES_VIDEO:
                videos.append((ruta.relative_to(carpeta).as_posix(), sub.name, etiqueta))
    return videos


def nombre_esqueleto(video_relativo: str) -> str:
    """'no caida/1 (5).mp4' -> 'no caida__1 (5).mp4.npz'.

    Se conserva la carpeta y la extensión: '1 (5).avi' y '1 (5).mp4' son videos distintos.
    """
    return video_relativo.replace("/", "__") + ".npz"


# ------------------------------------------------------------------ momento de la caída

def altura_cabeza(esqueletos: np.ndarray) -> np.ndarray:
    """Altura de la cabeza por frame, en fracción del alto de la imagen (crece hacia abajo).

    Se usa la nariz; si no es visible, el punto medio de los hombros. NaN sin persona.
    La cabeza es la parte que más baja en cualquier caída, incluso desde una silla.
    """
    nariz = esqueletos[:, NARIZ, 1].astype(float)
    hombros = (esqueletos[:, HOMBRO_IZQ, 1] + esqueletos[:, HOMBRO_DER, 1]).astype(float) / 2
    visible = esqueletos[:, NARIZ, 3] > 0.5
    return np.where(visible, nariz, hombros)


def _mediana_movil(x: np.ndarray, k: int = 5) -> np.ndarray:
    if len(x) < k:
        return x
    r = k // 2
    xp = np.pad(x, r, mode="edge")
    return np.array([np.median(xp[i:i + k]) for i in range(len(x))])


def buscar_caida(
    t: np.ndarray, esqueletos: np.ndarray, horizonte_s: float = 1.0, minimo: float = 0.08
) -> tuple[float, float, float] | None:
    """Estima (inicio_s, fin_s, descenso) de la caída principal de un video.

    Se busca el tramo de `horizonte_s` segundos en que la cabeza baja más. El
    inicio es cuando ya bajó el 10 % de ese descenso y el fin cuando llega al 90 %
    (o más, si sigue bajando). `descenso` está en fracción del alto de la imagen:
    por debajo de ~0.15 la marca es dudosa y conviene revisarla a mano.
    Devuelve None si no hay persona suficiente o la cabeza casi no baja.
    """
    t = np.asarray(t, float)
    y = altura_cabeza(np.asarray(esqueletos, float))
    validos = np.isfinite(y)
    if validos.sum() < 6:
        return None
    tv = t[validos]
    yv = _mediana_movil(y[validos])  # quita saltos sueltos de MediaPipe
    caida_en = np.interp(tv + horizonte_s, tv, yv) - yv
    i = int(np.argmax(caida_en))
    descenso = float(caida_en[i])
    if descenso < minimo:
        return None
    base = yv[i]
    tramo = (tv >= tv[i]) & (tv <= tv[i] + horizonte_s + 1e-9)
    tt, yy = tv[tramo], yv[tramo] - base
    inicio = float(tt[np.argmax(yy >= 0.1 * descenso)])
    j = int(np.argmax(yy >= 0.9 * descenso))
    fin = float(tt[j])
    # Si la cabeza sigue bajando después del horizonte (caídas lentas), se alarga el fin
    k = np.searchsorted(tv, fin)
    while k + 1 < len(tv) and yv[k + 1] > yv[k] + 0.005:
        k += 1
    fin = max(fin, float(tv[k]))
    if fin - inicio < 0.2:
        centro = (inicio + fin) / 2
        inicio, fin = max(float(tv[0]), centro - 0.1), min(float(tv[-1]), centro + 0.1)
    descenso_total = float(np.interp(fin, tv, yv) - np.interp(inicio, tv, yv))
    return round(inicio, 2), round(fin, 2), round(max(descenso, descenso_total), 3)


# ------------------------------------------------------------------ escenas

def firma_escena(frames_grises: list[np.ndarray]) -> np.ndarray:
    """Promedio de varios frames reducidos a 32x18: el fondo queda y la persona se difumina."""
    m = np.mean(np.stack(frames_grises).astype(float), axis=0).ravel()
    return (m - m.mean()) / (m.std() + 1e-6)


def agrupar_escenas(firmas: np.ndarray, resoluciones: list[str], parecido: float = 0.9) -> np.ndarray:
    """Agrupa videos con fondo casi igual (correlación >= `parecido`) y la misma resolución.

    Algoritmo de líder: cada video se une al primer grupo cuyo representante se le
    parece lo suficiente; si no hay ninguno, abre un grupo nuevo.
    """
    grupos = np.full(len(firmas), -1)
    lideres: list[int] = []
    n = firmas.shape[1] if len(firmas) else 1
    for i in range(len(firmas)):
        mejor, mejor_c = -1, parecido
        for g, j in enumerate(lideres):
            if resoluciones[j] != resoluciones[i]:
                continue
            c = float(firmas[i] @ firmas[j]) / n
            if c >= mejor_c:
                mejor, mejor_c = g, c
        if mejor < 0:
            lideres.append(i)
            mejor = len(lideres) - 1
        grupos[i] = mejor
    return grupos


def elegir_prueba(lista: pd.DataFrame, fraccion: float, semilla: int) -> pd.Series:
    """Reserva escenas completas para la prueba final: ~`fraccion` de los videos de cada clase."""
    split = pd.Series("entrenamiento", index=lista.index)
    if fraccion <= 0:
        return split
    rng = np.random.default_rng(semilla)
    clase_escena = lista.groupby("escena")["etiqueta"].agg(lambda s: int(round(s.mean())))
    for etiqueta in (0, 1):
        # copy(): desde pandas 3 el arreglo del índice es de solo lectura y shuffle lo modifica
        escenas = clase_escena[clase_escena == etiqueta].index.to_numpy().copy()
        rng.shuffle(escenas)
        meta = fraccion * (lista["etiqueta"] == etiqueta).sum()
        acumulado = 0
        for e in escenas:
            if acumulado >= meta:
                break
            en_escena = lista["escena"] == e
            split[en_escena] = "prueba"
            acumulado += int((lista.loc[en_escena, "etiqueta"] == etiqueta).sum())
    return split


# ------------------------------------------------------------------ ventanas

def ventanas_de_fila(fila: pd.Series, datos, ventana_s: float, post_s: float, paso_s: float) -> list[dict]:
    """Ventanas de un video de la lista.

    * Clip corto: una sola ventana con todos los frames y la etiqueta de su carpeta.
    * Video largo sin caída: ventanas deslizantes, todas normales (0).
    * Video largo con caída: ventanas deslizantes etiquetadas con el momento de la
      caída (las ventanas dudosas cerca de la caída se descartan, igual que en
      construir_dataset.py).
    """
    t, esq = datos["t"], datos["esqueletos"]
    aspecto = float(datos["ancho"]) / float(datos["alto"])
    if int(fila["corto"]) == 1:
        x = variables_ventana(t, esq, aspecto, min(ventana_s, float(t[-1] - t[0]) + 1e-6), post_s)
        if x is None:
            return []
        f = {"t_fin": round(float(t[-1]), 3), "etiqueta": int(fila["etiqueta"])}
        f.update(dict(zip(NOMBRES_VARIABLES, x)))
        return [f]
    caidas = []
    if int(fila["etiqueta"]) == 1:
        if pd.isna(fila["caida_inicio_s"]) or pd.isna(fila["caida_fin_s"]):
            return []  # video de caída sin momento conocido: no se puede etiquetar por ventanas
        caidas = [(float(fila["caida_inicio_s"]), float(fila["caida_fin_s"]))]
    return ventanas_de_video(t, esq, aspecto, caidas, ventana_s, post_s, paso_s)
