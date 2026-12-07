"""Pruebas del importador de OmniFall (sin videos): python -m pytest tests"""
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "scripts"))

import importar_omnifall as om  # noqa: E402


def test_buscar_videos_por_ruta_de_omnifall(tmp_path):
    for rel in ["dataset/chute01/cam6.avi", "dataset/chute02/cam6.avi",
                "Coffee_room_01/Videos/video (14).avi",
                "Subject1Activity1Trial1Camera1.zip"]:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(b"")
    indice = om.indexar(tmp_path)
    assert om.buscar("chute02/cam6", indice).parent.name == "chute02"
    assert om.buscar("Coffee_room_01/video_14", indice).name == "video (14).avi"
    assert om.buscar("Subject1/Activity1/Trial1/Subject1Activity1Trial1Camera1", indice).suffix == ".zip"
    assert om.buscar("chute03/cam6", indice) is None


def test_hora_en_nombre_de_imagen():
    a = om.hora_de("2018-07-04T12_04_17.997886.png")
    b = om.hora_de("2018-07-04T12_04_18.497886.png")
    assert abs((b - a) - 0.5) < 1e-6
    assert om.hora_de("frame_0001.png") is None


def test_filas_proyecto():
    filas = [
        {"path": "chute01/cam1", "label": "0", "start": "0", "end": "5", "subject": "1"},
        {"path": "chute01/cam1", "label": "1", "start": "5", "end": "6.5", "subject": "1"},
        {"path": "chute01/cam1", "label": "2", "start": "6.5", "end": "9", "subject": "1"},
        {"path": "chute02/cam1", "label": "3", "start": "0", "end": "2", "subject": "1"},
    ]
    hechos = {om.nombre_salida("mcfd", "chute01/cam1"), om.nombre_salida("mcfd", "chute02/cam1")}
    salida = om.filas_proyecto("mcfd", filas, {"chute02/cam1"}, hechos)
    caida = [s for s in salida if s["caida_inicio_s"] != ""]
    assert len(salida) == 2 and len(caida) == 1
    assert caida[0]["caida_inicio_s"] == 5 and caida[0]["caida_fin_s"] == 6.5
    sentarse = [s for s in salida if s["caida_inicio_s"] == ""][0]
    assert sentarse["split"] == "prueba" and sentarse["persona"] == "mcfd_s1"
    assert "." not in om.nombre_salida("le2i", "Coffee_room_01/video_14")


def test_fps_mal_declarados_se_corrigen_con_las_etiquetas():
    # Multiple Cameras Fall: el archivo dice 120 fps, 1568 frames, y las etiquetas llegan a 52 s
    assert abs(om.fps_real(120.0, 1568, 52.0) - 1568 / 52.0) < 1e-9
    # Si coinciden más o menos (las etiquetas pueden terminar un poco antes), se usa el del archivo
    assert om.fps_real(30.0, 1500, 45.0) == 30.0
    assert om.fps_real(float("nan"), 0, None) == 30.0
