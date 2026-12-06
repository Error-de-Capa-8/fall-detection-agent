"""Genera los audios de las preguntas y prueba el altavoz y el micrófono.

Uso:
    python scripts/probar_voz.py            # genera audios si faltan, reproduce uno y escucha
    python scripts/probar_voz.py --forzar   # vuelve a generar los audios (si cambió las frases)
"""
import argparse

import _raiz  # noqa: F401

from src.alerts.escucha import Escucha, interpretar
from src.alerts.voz import Voz, generar_audios
from src.config import CONFIG, DIR_VOZ

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--forzar", action="store_true")
    args = parser.parse_args()

    print("Generando audios (necesita internet la primera vez)...")
    generar_audios(DIR_VOZ, CONFIG.voz_tts, forzar=args.forzar)

    print("Reproduciendo la primera pregunta por el altavoz...")
    Voz(DIR_VOZ).decir("pregunta_1")

    indice = int(CONFIG.microfono_indice) if CONFIG.microfono_indice else None
    escucha = Escucha(CONFIG.idioma_voz, indice)
    print("Diga «estoy bien» (tiene 8 segundos)...")
    texto = escucha.escuchar(8)
    if texto is None:
        print("No se escuchó nada. Revise el micrófono predeterminado del sistema o MICROFONO_INDICE.")
    else:
        print(f"Se entendió: «{texto}» → interpretación: {interpretar(texto)}")
