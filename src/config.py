"""Configuración central del proyecto.

Todos los parámetros tienen un valor por defecto y se pueden cambiar en el
archivo `.env` de la raíz del repositorio (ver `.env.ejemplo`).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent


def _cargar_env(ruta: Path) -> None:
    """Carga líneas CLAVE=VALOR de un archivo .env sin librerías externas."""
    if not ruta.exists():
        return
    for linea in ruta.read_text(encoding="utf-8").splitlines():
        linea = linea.strip()
        if not linea or linea.startswith("#") or "=" not in linea:
            continue
        clave, valor = linea.split("=", 1)
        os.environ.setdefault(clave.strip(), valor.strip().strip('"').strip("'"))


_cargar_env(RAIZ / ".env")


def _float(nombre: str, defecto: float) -> float:
    valor = os.environ.get(nombre, "").strip()
    return float(valor) if valor else defecto


def _int(nombre: str, defecto: int) -> int:
    valor = os.environ.get(nombre, "").strip()
    return int(valor) if valor else defecto


def _texto(nombre: str, defecto: str = "") -> str:
    return os.environ.get(nombre, defecto).strip()


# ---------------------------------------------------------------- rutas
# EXPERIMENTO permite tener varios modelos entrenados con datos distintos sin que se pisen:
# con EXPERIMENTO=omnifall, las etiquetas, la tabla de ventanas, el modelo y los reportes
# usan archivos propios (…_omnifall). Vacío = los archivos de siempre.
EXPERIMENTO = os.environ.get("EXPERIMENTO", "").strip()
_SUFIJO = f"_{EXPERIMENTO}" if EXPERIMENTO else ""

DIR_MODELOS = RAIZ / "models"
RUTA_MODELO = DIR_MODELOS / f"modelo_caidas{_SUFIJO}.joblib"
RUTA_MODELO_POSE = DIR_MODELOS / "pose_landmarker_lite.task"
DIR_VOZ = RAIZ / "temp" / "voz"
DIR_CLIPS = RAIZ / "temp" / "clips"
RUTA_LOG_ALERTAS = RAIZ / "temp" / "alertas.log"

DIR_VIDEOS = RAIZ / "data" / "raw" / "videos"
RUTA_ETIQUETAS = RAIZ / "data" / f"etiquetas{_SUFIJO}.csv"  # se sube a Git; los videos no
DIR_ESQUELETOS = RAIZ / "data" / "processed" / "esqueletos"
RUTA_VENTANAS = RAIZ / "data" / "processed" / f"ventanas{_SUFIJO}.csv"
DIR_REPORTES = RAIZ / "reports" / EXPERIMENTO if EXPERIMENTO else RAIZ / "reports"


@dataclass(frozen=True)
class Config:
    # Cámara (el celular por USB con DroidCam aparece como una cámara más)
    camara_indice: int = _int("CAMARA_INDICE", 1)
    ancho_proceso: int = _int("ANCHO_PROCESO", 640)   # se reduce el frame a este ancho
    fps_objetivo: float = _float("FPS_OBJETIVO", 15)   # frames por segundo que se analizan

    # Ventana de análisis (Semana 4: variables por ventana)
    ventana_s: float = _float("VENTANA_S", 2.0)        # duración de cada ventana
    post_s: float = _float("POST_S", 0.7)              # tramo final donde se mide la inmovilidad
    paso_s: float = _float("PASO_S", 0.25)             # cada cuánto se evalúa una ventana

    # Video del evento
    buffer_s: float = _float("BUFFER_S", 8)            # segundos guardados antes del evento
    post_evento_s: float = _float("POST_EVENTO_S", 4)  # segundos grabados después del evento

    # Verificación por voz
    intentos: int = _int("INTENTOS", 3)
    espera_respuesta_s: float = _float("ESPERA_RESPUESTA_S", 6)
    idioma_voz: str = _texto("IDIOMA_VOZ", "es-CO")
    # Palabra clave: solo se cancela diciendo una palabra al azar que se pide en cada pregunta
    # (la televisión no la dice). 0 = cancelar con una frase completa como «estoy bien».
    palabra_clave: bool = _int("PALABRA_CLAVE", 1) == 1
    microfono_indice: str = _texto("MICROFONO_INDICE")  # vacío = micrófono predeterminado
    voz_tts: str = _texto("VOZ_TTS", "es-CO-SalomeNeural")

    # Confirmación de postura (evita alarmas al sentarse): tras una posible caída se espera
    # CONFIRMAR_S segundos y se mira la inclinación del torso. Si sigue erguido, se descarta.
    confirmar_s: float = _float("CONFIRMAR_S", 1.0)    # 0 = preguntar de inmediato (sin confirmar)
    angulo_suelo: float = _float("ANGULO_SUELO", 45)   # inclinación mínima del torso: 0° de pie, 90° acostado

    # Alerta
    cooldown_s: float = _float("COOLDOWN_S", 60)
    telegram_token: str = _texto("TELEGRAM_BOT_TOKEN")
    telegram_chat_id: str = _texto("TELEGRAM_CHAT_ID")

    # Umbral manual (vacío = usar el que eligió el entrenamiento)
    umbral_manual: str = _texto("UMBRAL")

    # Entrenamiento (Semana 6: el costo de cada error)
    costo_falso_negativo: float = _float("COSTO_FN", 10)
    costo_falso_positivo: float = _float("COSTO_FP", 1)
    semilla: int = _int("SEMILLA", 42)


CONFIG = Config()
