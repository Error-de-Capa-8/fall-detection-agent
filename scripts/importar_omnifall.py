"""Importa videos largos de datasets públicos usando las etiquetas de OmniFall.

OmniFall (https://huggingface.co/datasets/simplexsigil2/omnifall) publica, para varios
datasets de caídas, qué pasa en cada segundo de cada video (caminar, caer, en el suelo,
sentarse, acostarse, levantarse...) y quién aparece (sujeto). Los videos NO vienen en
OmniFall: se descargan de cada dataset original y se ponen en

    data/omnifall/videos/<dataset>/...

con la estructura de carpetas que traiga la descarga. Por ejemplo:

    data/omnifall/videos/mcfd/dataset/chute01/cam1.avi ...
    data/omnifall/videos/up_fall/Subject1Activity1Trial1Camera1.zip ...   (zips de imágenes)

Este script:
  1. Descarga las etiquetas de OmniFall si faltan (unos MB).
  2. Busca el video (o el zip de imágenes) de cada fila de las etiquetas.
  3. Extrae el esqueleto con MediaPipe igual que extraer_esqueletos.py y lo guarda en
     data/processed/esqueletos/ (si se interrumpe, sigue donde iba).
  4. Escribe data/etiquetas_omnifall.csv con el formato del proyecto:
     - caída = los tramos con etiqueta «fall» de OmniFall;
     - sentarse, acostarse, levantarse, caminar... = actividad normal;
     - persona = dataset + sujeto real (por ejemplo up_fall_s3);
     - split = «prueba» para los sujetos de prueba oficiales de OmniFall (cross-subject).

Después se entrena como siempre, pero con EXPERIMENTO=omnifall para no pisar el modelo
del resto del equipo:

    python scripts/importar_omnifall.py --datasets up_fall mcfd
    EXPERIMENTO=omnifall python scripts/construir_dataset.py
    EXPERIMENTO=omnifall python scripts/entrenar.py --curva-aprendizaje
    EXPERIMENTO=omnifall python -m src.app

Opciones útiles:
    --camaras 1        en UP-Fall, usar solo la cámara 1 (la mitad de datos y de tiempo);
                       no afecta a los demás datasets
    --limite 20        procesar solo 20 videos, para probar que todo funciona
    --solo-revisar     no extrae nada: dice qué videos encontró y cuáles faltan
"""
import argparse
import csv
import os
import re
import time
import unicodedata
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np

import _raiz  # noqa: F401

from src.config import CONFIG, DIR_ESQUELETOS, RAIZ, RUTA_MODELO_POSE
from src.ml.ventanas import COLUMNAS_ETIQUETAS

DIR_OMNIFALL = RAIZ / "data" / "omnifall"
URL_OMNIFALL = "https://huggingface.co/datasets/simplexsigil2/omnifall/resolve/main"
# Nombre en la línea de comandos -> nombre de los archivos de OmniFall
DATASETS = {
    "up_fall": ("up_fall", "up_fall"),
    "mcfd": ("mcfd", "mcfd"),
    "le2i": ("le2i", "le2i"),
    "caucafall": ("caucafall", "caucafall"),
    "gmdcsa24": ("GMDCSA24", "gmdcsa24"),
    "cmdfall": ("cmdfall", "cmdfall"),
    "edf": ("edf", "edf"),
    "occu": ("occu", "occu"),
}
ETIQUETA_CAIDA = 1  # «fall» en OmniFall
NOMBRES_CLASES = ["walk", "fall", "fallen", "sit_down", "sitting", "lie_down", "lying", "stand_up",
                  "standing", "other"]
EXT_VIDEO = {".mp4", ".avi", ".mov", ".mkv", ".mpg", ".mpeg", ".wmv", ".m4v"}
EXT_IMAGEN = {".png", ".jpg", ".jpeg", ".bmp"}
FPS_IMAGENES = 18.0  # si los nombres de las imágenes no traen la hora (UP-Fall graba a ~18 fps)


# ------------------------------------------------------------------ etiquetas de OmniFall

def descargar(url: str, destino: Path) -> None:
    if destino.exists():
        return
    destino.parent.mkdir(parents=True, exist_ok=True)
    print(f"  descargando {url}")
    temporal = destino.with_suffix(destino.suffix + ".descargando")
    urllib.request.urlretrieve(url, temporal)
    temporal.replace(destino)


def etiquetas_de(dataset: str) -> tuple[list[dict], set[str]]:
    """Filas de etiquetas de OmniFall y rutas de los videos de prueba (cross-subject)."""
    archivo, carpeta_split = DATASETS[dataset]
    ruta = DIR_OMNIFALL / "labels" / f"{archivo}.csv"
    descargar(f"{URL_OMNIFALL}/labels/{archivo}.csv", ruta)
    filas = list(csv.DictReader(open(ruta, encoding="utf-8")))
    ruta_prueba = DIR_OMNIFALL / "splits" / f"{carpeta_split}_test.csv"
    try:
        descargar(f"{URL_OMNIFALL}/splits/cs/{carpeta_split}/test.csv", ruta_prueba)
        prueba = {f["path"] for f in csv.DictReader(open(ruta_prueba, encoding="utf-8"))}
    except Exception as error:  # algunos datasets no tienen prueba (por ejemplo mcfd)
        print(f"  {dataset}: sin lista de prueba oficial ({error})")
        prueba = set()
    return filas, prueba


# ------------------------------------------------------------------ encontrar los videos

def _norm(texto: str) -> str:
    sin_tildes = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", sin_tildes.lower())


def indexar(carpeta: Path) -> dict[str, list[Path]]:
    """Videos, zips y carpetas de imágenes de la descarga, por nombre normalizado (sin extensión)."""
    indice: dict[str, list[Path]] = defaultdict(list)
    if not carpeta.exists():
        return indice
    for ruta in carpeta.rglob("*"):
        suf = ruta.suffix.lower()
        if ruta.is_file() and (suf in EXT_VIDEO or suf == ".zip"):
            indice[_norm(ruta.stem)].append(ruta)
        elif ruta.is_dir() and any(p.suffix.lower() in EXT_IMAGEN for p in ruta.iterdir() if p.is_file()):
            indice[_norm(ruta.name)].append(ruta)
    return indice


def buscar(ruta_omnifall: str, indice: dict[str, list[Path]]) -> Path | None:
    """`chute01/cam6` -> .../chute01/cam6.avi. El nombre del archivo debe coincidir y cada
    carpeta de la ruta de OmniFall debe aparecer entre las carpetas que lo contienen."""
    partes = ruta_omnifall.split("/")
    candidatos = indice.get(_norm(partes[-1]), [])
    carpetas = [_norm(p) for p in partes[:-1]]
    for c in candidatos:
        superiores = {_norm(p) for p in c.parts[:-1]}
        if all(x in superiores for x in carpetas):
            return c
    # UP-Fall: el nombre del zip ya trae sujeto, actividad y prueba; las carpetas pueden faltar
    return candidatos[0] if len(candidatos) == 1 else None


def nombre_salida(dataset: str, ruta_omnifall: str) -> str:
    """Nombre único del esqueleto (y del «video» en etiquetas_omnifall.csv)."""
    return "omnifall__" + dataset + "__" + re.sub(r"[^A-Za-z0-9_-]+", "_", ruta_omnifall.replace("/", "__"))


# ------------------------------------------------------------------ esqueletos

_HORA = re.compile(r"(\d{4})-(\d{2})-(\d{2})[T_ ](\d{2})[_:\-](\d{2})[_:\-](\d{2})(?:[._](\d+))?")


def hora_de(nombre: str) -> float | None:
    """Segundos desde una fecha de referencia si el nombre trae fecha y hora (UP-Fall), si no None."""
    m = _HORA.search(nombre)
    if not m:
        return None
    a, mes, d, h, mi, s, frac = m.groups()
    t = datetime(int(a), int(mes), int(d), int(h), int(mi), int(s)).timestamp()
    return t + (float("0." + frac) if frac else 0.0)


def _frames_de_imagenes(nombres: list[str], leer, duracion_etiquetas: float | None = None):
    """Recorre imágenes ordenadas y entrega (t, frame) a ~FPS_OBJETIVO con la hora real si existe."""
    import cv2

    nombres = sorted(n for n in nombres if Path(n).suffix.lower() in EXT_IMAGEN)
    horas = [hora_de(Path(n).name) for n in nombres]
    con_hora = all(h is not None for h in horas) and len(nombres) > 1
    t0 = horas[0] if con_hora else 0.0
    fps = len(nombres) / duracion_etiquetas if (not con_hora and duracion_etiquetas) else FPS_IMAGENES
    # Se toman frames sobre una grilla de 1/FPS_OBJETIVO s. Con imágenes a ~20 fps espaciadas de forma
    # irregular, exigir una distancia mínima entre frames dejaba solo ~10 fps; la grilla deja ~15, como en vivo.
    paso = 1.0 / CONFIG.fps_objetivo
    siguiente = -1e9
    for i, n in enumerate(nombres):
        t = (horas[i] - t0) if con_hora else i / fps
        if t < siguiente:
            continue
        frame = cv2.imdecode(np.frombuffer(leer(n), np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            continue
        siguiente = max(siguiente + paso, t + 0.5 * paso)
        yield t, frame


def fps_real(fps_archivo: float, total_frames: int, duracion_etiquetas: float | None) -> float:
    """Frames por segundo con que se deben leer los tiempos del video.

    Algunos videos viejos declaran mal sus fps en el archivo (en Multiple Cameras Fall dicen
    ~120 y en realidad son ~30: caminar daba 4-9 torsos/s en vez de 1-2). Si la duración
    según el archivo y la de las etiquetas de OmniFall difieren más de 1,5 veces, se confía
    en las etiquetas, que son las que marcan dónde está la caída.
    """
    if not np.isfinite(fps_archivo) or fps_archivo <= 1 or fps_archivo > 1000:
        fps_archivo = 30.0
    if duracion_etiquetas and total_frames > 1:
        razon = (total_frames / fps_archivo) / duracion_etiquetas
        if razon > 1.5 or razon < 1 / 1.5:
            return total_frames / duracion_etiquetas
    return fps_archivo


def _frames_de_video(ruta: Path, duracion_etiquetas: float | None = None):
    import cv2

    cap = cv2.VideoCapture(str(ruta))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = fps_real(cap.get(cv2.CAP_PROP_FPS) or 30.0, total, duracion_etiquetas)
    cada = max(1, round(fps / CONFIG.fps_objetivo))
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % cada == 0:
            yield i / fps, frame
        i += 1
    cap.release()


def extraer(origen: str, salida: str, duracion_etiquetas: float | None = None) -> str:
    """Esqueletos de un video, un zip de imágenes o una carpeta de imágenes. Devuelve un error o ''."""
    from src.vision.camara import redimensionar
    from src.vision.pose import DetectorPose

    ruta = Path(origen)
    try:
        if ruta.is_dir():
            frames = _frames_de_imagenes([p.name for p in ruta.iterdir()], lambda n: (ruta / n).read_bytes(),
                                         duracion_etiquetas)
        elif ruta.suffix.lower() == ".zip":
            zf = zipfile.ZipFile(ruta)
            frames = _frames_de_imagenes(zf.namelist(), zf.read, duracion_etiquetas)
        else:
            frames = _frames_de_video(ruta, duracion_etiquetas)
        pose = DetectorPose(RUTA_MODELO_POSE)
        tiempos, esqueletos, forma = [], [], None
        for t, frame in frames:
            frame = redimensionar(frame, CONFIG.ancho_proceso)
            forma = frame.shape[:2]
            tiempos.append(t)
            esqueletos.append(pose.procesar(frame, t))
        pose.cerrar()
    except Exception as error:
        return f"{ruta.name}: {error}"
    if len(tiempos) < 2:
        return f"{ruta.name}: no se pudo leer"
    fps = (len(tiempos) - 1) / max(tiempos[-1] - tiempos[0], 1e-3)
    np.savez_compressed(salida, t=np.array(tiempos), esqueletos=np.stack(esqueletos),
                        alto=forma[0], ancho=forma[1], fps=fps)
    return ""


# ------------------------------------------------------------------ etiquetas del proyecto

def filas_proyecto(dataset: str, filas: list[dict], prueba: set[str], hechos: set[str]) -> list[dict]:
    """Convierte las etiquetas de OmniFall al formato de data/etiquetas.csv (una fila por caída)."""
    por_video: dict[str, list[dict]] = defaultdict(list)
    for f in filas:
        por_video[f["path"]].append(f)
    salida = []
    for ruta, tramos in sorted(por_video.items()):
        nombre = nombre_salida(dataset, ruta)
        if nombre not in hechos:
            continue
        persona = f"{dataset}_s{tramos[0]['subject']}"
        split = "prueba" if ruta in prueba else "entrenamiento"
        caidas = sorted((float(f["start"]), float(f["end"])) for f in tramos if int(f["label"]) == ETIQUETA_CAIDA)
        if not caidas:
            salida.append({"video": nombre, "persona": persona, "caida_inicio_s": "", "caida_fin_s": "", "split": split})
        for ini, fin in caidas:
            salida.append({"video": nombre, "persona": persona, "caida_inicio_s": round(ini, 3),
                           "caida_fin_s": round(fin, 3), "split": split})
    return salida


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["up_fall", "mcfd"], choices=sorted(DATASETS))
    parser.add_argument("--videos", default=str(DIR_OMNIFALL / "videos"),
                        help="carpeta con una subcarpeta por dataset (data/omnifall/videos/<dataset>/...)")
    parser.add_argument("--camaras", nargs="+", type=int, default=None,
                        help="solo en UP-Fall: usar estas cámaras, por ejemplo --camaras 1. "
                             "Los demás datasets usan siempre todas sus cámaras")
    parser.add_argument("--procesos", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--limite", type=int, default=0, help="procesar solo N videos (para probar)")
    parser.add_argument("--solo-revisar", action="store_true", help="solo decir qué videos se encontraron")
    parser.add_argument("--salida", default=str(RAIZ / "data" / "etiquetas_omnifall.csv"))
    args = parser.parse_args()

    from src.vision.pose import asegurar_modelo_pose

    DIR_ESQUELETOS.mkdir(parents=True, exist_ok=True)
    trabajos, por_dataset = [], {}
    for dataset in args.datasets:
        filas, prueba = etiquetas_de(dataset)
        if args.camaras and dataset == "up_fall":  # UP-Fall trae 2 cámaras del mismo intento
            filas = [f for f in filas if int(f["cam"]) in args.camaras]
        rutas = sorted({f["path"] for f in filas})
        indice = indexar(Path(args.videos) / dataset)
        encontrados = {r: buscar(r, indice) for r in rutas}
        ya_extraidos = {r for r in rutas if (DIR_ESQUELETOS / f"{nombre_salida(dataset, r)}.npz").exists()}
        faltan = [r for r, c in encontrados.items() if c is None and r not in ya_extraidos]
        sujetos = sorted({f["subject"] for f in filas}, key=lambda s: int(s) if s.lstrip("-").isdigit() else 0)
        print(f"\n{dataset}: {len(rutas)} videos en las etiquetas · ya extraídos {len(ya_extraidos)} · "
              f"por extraer {sum(1 for r, c in encontrados.items() if c is not None and r not in ya_extraidos)} · "
              f"faltan {len(faltan)} · sujetos {len(sujetos)} · de prueba {len([r for r in rutas if r in prueba])}")
        if faltan:
            print(f"  ejemplos que faltan: {faltan[:3]}")
            if len(faltan) == len(rutas) and not ya_extraidos:
                print(f"  Revise que la descarga esté en {Path(args.videos) / dataset}")
        por_dataset[dataset] = (filas, prueba)
        for r, c in encontrados.items():
            if c is not None:
                trabajos.append((dataset, r, c))
    if args.limite:
        trabajos = trabajos[: args.limite]
    if args.solo_revisar:
        return
    hay_extraidos = any(DIR_ESQUELETOS.glob("omnifall__*.npz"))
    if not trabajos and not hay_extraidos:
        raise SystemExit("\nNo se encontró ningún video. Revise la carpeta de descargas.")

    asegurar_modelo_pose(RUTA_MODELO_POSE)
    # Duración de cada video según las etiquetas (fin del último tramo), para corregir fps mal declarados
    duraciones = {d: {} for d in por_dataset}
    for d, (filas, _) in por_dataset.items():
        for f in filas:
            duraciones[d][f["path"]] = max(duraciones[d].get(f["path"], 0.0), float(f["end"]))
    pendientes = [(d, r, c) for d, r, c in trabajos
                  if not (DIR_ESQUELETOS / f"{nombre_salida(d, r)}.npz").exists()]
    if pendientes:
        print(f"\nExtrayendo esqueletos de {len(pendientes)} videos con {args.procesos} procesos "
              "(el paso lento; si lo interrumpe, sigue donde iba)...")
        inicio = time.time()
        with ProcessPoolExecutor(max_workers=args.procesos) as ex:
            tareas = {ex.submit(extraer, str(c), str(DIR_ESQUELETOS / f"{nombre_salida(d, r)}.npz"),
                                duraciones[d].get(r)): r
                      for d, r, c in pendientes}
            for k, tarea in enumerate(as_completed(tareas), 1):
                error = tarea.result()
                if error:
                    print(f"  {error}")
                if k % 25 == 0 or k == len(tareas):
                    resta = (time.time() - inicio) / k * (len(tareas) - k)
                    print(f"  {k}/{len(tareas)} videos · faltan ~{resta / 60:.0f} min")

    # Todo lo ya extraído entra en las etiquetas, aunque su video ya se haya borrado
    # (así se puede descargar por partes: extraer, borrar los videos y seguir con otra parte).
    hechos = {nombre_salida(d, r) for d, (filas, _) in por_dataset.items() for r in {f["path"] for f in filas}
              if (DIR_ESQUELETOS / f"{nombre_salida(d, r)}.npz").exists()}
    salida = []
    for dataset, (filas, prueba) in por_dataset.items():
        salida.extend(filas_proyecto(dataset, filas, prueba, hechos))
    if not salida:
        raise SystemExit("No hay esqueletos para escribir etiquetas.")
    # Los videos propios grabados con grabar_video.py (EXPERIMENTO=omnifall) se guardan en este mismo
    # archivo: se conservan al reescribirlo.
    propias = []
    if Path(args.salida).exists():
        with open(args.salida, encoding="utf-8") as f:
            propias = [{c: r.get(c) or "" for c in COLUMNAS_ETIQUETAS} for r in csv.DictReader(f)
                       if not (r.get("video") or "").startswith("omnifall__")]
    with open(args.salida, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNAS_ETIQUETAS)
        w.writeheader()
        w.writerows(salida + propias)
    if propias:
        print(f"Se conservaron {len(propias)} filas de videos propios (grabar_video.py).")

    videos = {s["video"]: s for s in salida}
    print(f"\nGuardado {args.salida}: {len(videos)} videos, "
          f"{sum(1 for s in salida if s['caida_inicio_s'] != '')} caídas, "
          f"{len({s['persona'] for s in salida})} personas "
          f"({sum(1 for v in videos.values() if v['split'] == 'prueba')} videos de prueba).")
    print("\nSiguiente paso:\n    EXPERIMENTO=omnifall python scripts/construir_dataset.py\n"
          "    EXPERIMENTO=omnifall python scripts/entrenar.py --curva-aprendizaje")


if __name__ == "__main__":
    main()
