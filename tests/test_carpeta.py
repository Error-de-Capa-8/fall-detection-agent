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
    splits_mezclados,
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


def test_escenas_transitivas():
    # A se parece a B y B a C, pero A y C no tanto: deben quedar en la misma escena
    rng = np.random.default_rng(1)
    base = rng.normal(size=576)
    ruido = [rng.normal(size=576) for _ in range(2)]
    a = base
    b = base + 0.33 * ruido[0]                    # corr(a, b) ~ 0.95
    c = base + 0.33 * ruido[0] + 0.35 * ruido[1]  # corr(b, c) ~ 0.95, corr(a, c) ~ 0.90
    firmas = np.stack([a, b, c, rng.normal(size=576)])
    firmas = (firmas - firmas.mean(1, keepdims=True)) / firmas.std(1, keepdims=True)
    corr = firmas @ firmas.T / 576
    assert corr[0, 1] >= 0.93 and corr[1, 2] >= 0.93 and corr[0, 2] < 0.93
    grupos = agrupar_escenas(firmas, ["1x1"] * 4, 0.93)
    assert grupos[0] == grupos[1] == grupos[2] != grupos[3]


def test_prueba_incluye_videos_largos():
    escenas = [f"e{i}" for i in range(20)]
    lista = pd.DataFrame({
        "escena": escenas * 2,
        "etiqueta": [1] * 10 + [0] * 10 + [1] * 10 + [0] * 10,
        "corto": [0] * 4 + [1] * 6 + [0] * 4 + [1] * 6 + [1] * 20,  # solo 4 escenas por clase tienen largos
    })
    split = elegir_prueba(lista.assign(split=""), 0.2, 3)
    lista["split"] = split
    prueba = lista[lista["split"] == "prueba"]
    assert ((prueba["corto"] == 0) & (prueba["etiqueta"] == 1)).any()
    assert ((prueba["corto"] == 0) & (prueba["etiqueta"] == 0)).any()
    assert splits_mezclados(lista) == []
