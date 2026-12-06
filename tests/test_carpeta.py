"""Pruebas del flujo de videos por carpetas: python -m pytest tests"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sinteticos import secuencia  # noqa: E402
from src.ml.carpeta import (  # noqa: E402
    agrupar_escenas,
    buscar_caida,
    elegir_prueba,
    es_clase_caida,
    listar_videos,
    nombre_esqueleto,
    ventanas_de_fila,
)


def test_clases_por_nombre_de_carpeta():
    assert es_clase_caida("caida") and es_clase_caida("Caídas") and es_clase_caida("fall")
    for n in ["no caida", "No Caída", "sin_caida", "adl", "normal", "sentarse"]:
        assert not es_clase_caida(n), n


def test_listar_videos(tmp_path):
    for rel in ["caida/1 (1).mp4", "caida/1 (1).avi", "no caida/1 (1).mp4", "no caida/desktop.ini"]:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(b"")
    videos = listar_videos(tmp_path)
    assert ("caida/1 (1).avi", "caida", 1) in videos
    assert ("no caida/1 (1).mp4", "no caida", 0) in videos
    assert len(videos) == 3
    # mismo número con distinta extensión o carpeta: esqueletos distintos
    nombres = {nombre_esqueleto(v) for v, _, _ in videos}
    assert len(nombres) == 3


def test_buscar_caida_encuentra_el_momento():
    t, e, (inicio, fin) = secuencia("caida", duracion=12, t_evento=7.0)
    r = buscar_caida(t, e)
    assert r is not None
    assert inicio - 0.3 <= r[0] <= fin and inicio <= r[1] <= fin + 0.5
    assert buscar_caida(*secuencia("de_pie", duracion=12)[:2]) is None


def test_escenas_y_prueba():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=576), rng.normal(size=576)
    firmas = np.stack([a, a + 0.01 * rng.normal(size=576), b, b, a])
    firmas = (firmas - firmas.mean(1, keepdims=True)) / firmas.std(1, keepdims=True)
    grupos = agrupar_escenas(firmas, ["1x1", "1x1", "1x1", "1x1", "2x2"])
    assert grupos[0] == grupos[1] != grupos[2] == grupos[3] != grupos[4]

    lista = pd.DataFrame({"escena": ["e1", "e1", "e2", "e3", "e4", "e5"], "etiqueta": [1, 1, 1, 0, 0, 0]})
    split = elegir_prueba(lista, 0.3, 0)
    assert set(split) == {"entrenamiento", "prueba"}
    # una escena va completa a un solo lado
    assert split.groupby(lista["escena"]).nunique().max() == 1


def _datos(t, e):
    return {"t": t, "esqueletos": e, "ancho": 640, "alto": 360}


def test_ventanas_clip_corto_y_largo():
    t, e, (inicio, fin) = secuencia("caida", duracion=12, t_evento=7.0)
    # clip corto: una sola ventana con la etiqueta de la carpeta
    corto = t <= 1.9
    fila = pd.Series({"corto": 1, "etiqueta": 1, "caida_inicio_s": np.nan, "caida_fin_s": np.nan})
    v = ventanas_de_fila(fila, _datos(t[corto], e[corto]), 2.0, 0.7, 0.25)
    assert len(v) == 1 and v[0]["etiqueta"] == 1
    # video largo de caída: hay ventanas de caída y normales
    fila = pd.Series({"corto": 0, "etiqueta": 1, "caida_inicio_s": inicio, "caida_fin_s": fin})
    etiquetas = {f["etiqueta"] for f in ventanas_de_fila(fila, _datos(t, e), 2.0, 0.7, 0.25)}
    assert etiquetas == {0, 1}
    # video largo de caída sin momento conocido: no aporta ventanas
    fila = pd.Series({"corto": 0, "etiqueta": 1, "caida_inicio_s": np.nan, "caida_fin_s": np.nan})
    assert ventanas_de_fila(fila, _datos(t, e), 2.0, 0.7, 0.25) == []
