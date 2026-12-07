"""Pruebas de la aplicación sin cámara: python -m pytest tests"""
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import app as A  # noqa: E402


def _aplicacion(estado):
    """Una Aplicacion sin cámara ni modelos: solo lo que usa _atender_tecla."""
    a = object.__new__(A.Aplicacion)
    a.estado = estado
    a.cancelado = threading.Event()
    a.iniciadas = []
    a._iniciar_verificacion = lambda t, prob: a.iniciadas.append((t, prob))
    return a


def test_c_cancela_solo_durante_la_verificacion():
    a = _aplicacion(A.VERIFICANDO)
    assert a._atender_tecla(ord("c"), 1.0) is False
    assert a.cancelado.is_set()
    b = _aplicacion(A.MONITOREO)
    b._atender_tecla(ord("C"), 1.0)  # mayúscula también
    assert not b.cancelado.is_set()


def test_p_simula_solo_en_monitoreo():
    a = _aplicacion(A.MONITOREO)
    a._atender_tecla(ord("p"), 2.5)
    assert a.iniciadas == [(2.5, 1.0)]
    b = _aplicacion(A.VERIFICANDO)
    b._atender_tecla(ord("p"), 2.5)
    assert b.iniciadas == []


def test_q_y_esc_salen_y_sin_tecla_no_hace_nada():
    assert _aplicacion(A.MONITOREO)._atender_tecla(ord("q"), 0.0) is True
    assert _aplicacion(A.MONITOREO)._atender_tecla(27, 0.0) is True
    a = _aplicacion(A.VERIFICANDO)
    assert a._atender_tecla(255, 0.0) is False  # 255 = ninguna tecla
    assert not a.cancelado.is_set() and a.iniciadas == []
