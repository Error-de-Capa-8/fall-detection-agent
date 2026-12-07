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


def agrupar_escenas(firmas: np.ndarray, resoluciones: list[str], parecido: float = 0.85) -> np.ndarray:
    """Agrupa videos con fondo casi igual (correlación >= `parecido`) y la misma resolución.

    La agrupación es transitiva (componentes conexas): si A se parece a B y B a C, los
    tres quedan en la misma escena aunque A y C no se parezcan tanto. Antes se comparaba
    cada video solo con el primero de cada grupo, y una misma grabación terminaba partida
    en varias «escenas»; esas partes podían caer una en entrenamiento y otra en prueba.
    """
    m = len(firmas)
    padre = np.arange(m)

    def raiz(i: int) -> int:
        while padre[i] != i:
            padre[i] = padre[padre[i]]
            i = int(padre[i])
        return i

    if m:
        n = firmas.shape[1]
        resoluciones = np.asarray(resoluciones)
        for r in np.unique(resoluciones):
            idx = np.flatnonzero(resoluciones == r)
            parecidos = (firmas[idx] @ firmas[idx].T) / n >= parecido
            for a, b in zip(*np.nonzero(np.triu(parecidos, k=1))):
                ra, rb = raiz(int(idx[a])), raiz(int(idx[b]))
                if ra != rb:
                    padre[max(ra, rb)] = min(ra, rb)
    # Numera los grupos en orden de aparición: 0, 1, 2...
    raices = [raiz(i) for i in range(m)]
    numero: dict[int, int] = {}
    return np.array([numero.setdefault(r, len(numero)) for r in raices], dtype=int)


def elegir_prueba(lista: pd.DataFrame, fraccion: float, semilla: int) -> pd.Series:
    """Reserva escenas completas para la prueba final: ~`fraccion` de los videos de cada clase.

    Se reservan primero escenas con videos largos, hasta ~`fraccion` de los videos largos
    de esa clase, para que la prueba también mida la detección dentro de un video continuo
    (como en vivo) y no solo clips cortos. Luego se completa con escenas de clips cortos.
    Una escena mucho más grande que lo que falta por reservar se salta, para que una sola
    escena no se lleve casi toda la prueba.
    """
    split = pd.Series("entrenamiento", index=lista.index)
    if fraccion <= 0:
        return split
    rng = np.random.default_rng(semilla)
    largo = (lista["corto"] == 0) if "corto" in lista else pd.Series(False, index=lista.index)
    por_escena = pd.DataFrame({
        "etiqueta": lista.groupby("escena")["etiqueta"].agg(lambda s: int(round(s.mean()))),
        "largos": largo.groupby(lista["escena"]).sum(),
    })
    for etiqueta in (0, 1):
        de_clase = lista["etiqueta"] == etiqueta
        meta_total = fraccion * de_clase.sum()
        meta_largos = fraccion * (de_clase & largo).sum()
        # copy(): desde pandas 3 el arreglo del índice es de solo lectura y shuffle lo modifica
        con_largos = por_escena[(por_escena["etiqueta"] == etiqueta) & (por_escena["largos"] > 0)].index.to_numpy().copy()
        solo_cortos = por_escena[(por_escena["etiqueta"] == etiqueta) & (por_escena["largos"] == 0)].index.to_numpy().copy()
        rng.shuffle(con_largos)
        rng.shuffle(solo_cortos)
        total = largos = 0
        for grupo, es_de_largos in ((con_largos, True), (solo_cortos, False)):
            for e in grupo:
                if total >= meta_total or (es_de_largos and largos >= meta_largos):
                    break
                en_escena = lista["escena"] == e
                n_escena = int((en_escena & de_clase).sum())
                falta = meta_total - total
                if n_escena > max(2 * falta, 1) and total > 0:
                    continue  # demasiado grande para lo que falta
                split[en_escena] = "prueba"
                total += n_escena
                largos += int((en_escena & de_clase & largo).sum())
    return split


def splits_mezclados(lista: pd.DataFrame) -> list[str]:
    """Escenas que tienen videos en entrenamiento y en prueba a la vez (no debe haber ninguna)."""
    por_escena = lista.groupby("escena")["split"].nunique()
    return sorted(por_escena[por_escena > 1].index)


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
