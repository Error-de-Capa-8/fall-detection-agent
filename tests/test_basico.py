"""Pruebas rápidas sin cámara: python -m pytest tests"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sinteticos import ASPECTO, secuencia  # noqa: E402
from src.alerts.escucha import interpretar  # noqa: E402
from src.ml.evaluacion import falsas_alarmas_por_hora, metricas, umbral_por_costo  # noqa: E402
from src.ml.linea_base import LineaBaseHeuristica  # noqa: E402
from src.ml.variables import NOMBRES_VARIABLES, angulo_torso, variables_ventana  # noqa: E402
from src.ml.ventanas import GRIS, etiquetar, ventanas_de_video  # noqa: E402


def _ventana(tipo, t_fin):
    t, e, _ = secuencia(tipo)
    m = (t > t_fin - 2.0) & (t <= t_fin)
    return dict(zip(NOMBRES_VARIABLES, variables_ventana(t[m], e[m], ASPECTO, 2.0, 0.7)))


def test_caida_vs_de_pie():
    caida = _ventana("caida", 9.6)
    de_pie = _ventana("de_pie", 9.6)
    assert caida["vel_max_cadera"] > 3 * max(de_pie["vel_max_cadera"], 0.1)
    assert caida["angulo_torso_final"] > 60 > de_pie["angulo_torso_final"]
    assert caida["aspecto_final"] > 1 > de_pie["aspecto_final"]


def test_acostarse_es_mas_lento_que_caer():
    assert _ventana("caida", 9.6)["vel_max_cadera"] > 2 * _ventana("acostarse", 10.5)["vel_max_cadera"]


def test_ventana_sin_persona_devuelve_none():
    t, e, _ = secuencia("de_pie")
    e[:] = np.nan
    assert variables_ventana(t[:30], e[:30], ASPECTO, 2.0, 0.7) is None


def test_independiente_de_la_distancia():
    # La misma caída más lejos (torso más pequeño) da variables parecidas.
    t, cerca, _ = secuencia("caida", torso=0.2)
    _, lejos, _ = secuencia("caida", torso=0.1)
    m = (t > 7.6) & (t <= 9.6)
    a = variables_ventana(t[m], cerca[m], ASPECTO, 2.0, 0.7)
    b = variables_ventana(t[m], lejos[m], ASPECTO, 2.0, 0.7)
    assert abs(a[4] - b[4]) < 5  # ángulo final
    assert abs(a[0] - b[0]) / a[0] < 0.5  # velocidad normalizada


def test_etiquetas_de_ventana():
    caidas = [(8.0, 8.8)]
    assert etiquetar(9.5, 2.0, caidas) == 1
    assert etiquetar(8.5, 2.0, caidas) == GRIS   # la caída aún no termina
    assert etiquetar(20.0, 2.0, caidas) == 0
    t, e, ev = secuencia("caida")
    filas = ventanas_de_video(t, e, ASPECTO, [ev], 2.0, 0.7, 0.25)
    assert sum(f["etiqueta"] for f in filas) >= 3


def test_regla_fija_detecta_caida_sintetica():
    X = pd.DataFrame([_ventana("caida", 9.6), _ventana("de_pie", 9.6)])[NOMBRES_VARIABLES]
    p = LineaBaseHeuristica().fit().predict_proba(X)[:, 1]
    assert p[0] > p[1]


def test_umbral_por_costo_prefiere_recall():
    y = np.array([0, 0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.45, 0.4, 0.9])
    u = umbral_por_costo(y, p, costo_fn=10, costo_fp=1)
    assert metricas(y, p, u)["recall"] == 1.0


def test_falsas_alarmas_por_hora():
    df = pd.DataFrame({"video": ["a"] * 4, "t_fin": [2, 3, 50, 3600], "etiqueta": [0] * 4})
    fa = falsas_alarmas_por_hora(df, np.array([0.9, 0.9, 0.9, 0.1]), 0.5, 2.0, refractario_s=30)
    assert 1.9 < fa < 2.1  # dos alarmas separadas en ~1 hora


def test_interpretar_respuestas():
    # Sin palabra clave: solo cancelan frases completas
    assert interpretar("Sí, estoy bien") == "bien"
    assert interpretar("sí") is None          # antes cancelaba: lo dice cualquier televisor
    assert interpretar("muy bien") is None
    assert interpretar("no estoy bien") == "ayuda"
    assert interpretar("no me siento bien") == "ayuda"
    assert interpretar("¡Ayuda!") == "ayuda"
    assert interpretar("ayúdame") == "ayuda"
    assert interpretar("me caí") == "ayuda"
    assert interpretar("hola") is None


def test_interpretar_con_palabra_clave():
    assert interpretar("naranja", "naranja") == "bien"
    assert interpretar("Naranja, estoy bien", "naranja") == "bien"
    assert interpretar("estoy bien", "naranja") is None              # sin la palabra no cancela
    assert interpretar("sí, muy bien, todo bien", "naranja") is None  # lo que diría una televisión
    assert interpretar("manzana", "naranja") is None                  # otra palabra
    assert interpretar("ayuda", "naranja") == "ayuda"                 # pedir ayuda siempre avisa
    assert interpretar("naranja, no me siento bien", "naranja") == "ayuda"


def test_palabras_clave_distintas_y_con_audio():
    import random

    from src.alerts.voz import FRASES, elegir_palabras

    palabras = elegir_palabras(3, random.Random(0))
    assert len(set(palabras)) == 3
    assert all(f"palabra_{p}" in FRASES for p in palabras)
    assert len(elegir_palabras(20, random.Random(1))) == 20


def test_angulo_torso_distingue_caer_de_sentarse():
    # La confirmación de postura de la app usa esta medida: tras caer el torso queda inclinado,
    # tras sentarse queda erguido.
    def final(tipo):
        t, e, (_, fin) = secuencia(tipo)
        return float(np.nanmedian(angulo_torso(e[t >= fin + 0.5], ASPECTO)))
    assert final("caida") > 60
    assert final("sentarse") < 45
    assert final("de_pie") < 20
    t, e, _ = secuencia("de_pie")
    e[:] = np.nan
    assert np.isnan(angulo_torso(e[:10], ASPECTO)).all()
