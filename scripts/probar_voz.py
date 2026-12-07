"""Genera los audios de las preguntas y prueba el altavoz y el micrófono.

Uso:
    python scripts/probar_voz.py            # genera audios si faltan, reproduce uno y escucha
    python scripts/probar_voz.py --forzar   # vuelve a generar los audios (si cambió las frases)
"""
import argparse

import _raiz  # noqa: F401

from src.alerts.escucha import Escucha, interpretar
from src.alerts.voz import Voz, elegir_palabras, generar_audios
from src.config import CONFIG, DIR_VOZ

if __name__ == "__main__":
    import faulthandler

    faulthandler.enable()  # si el audio falla en C (Segmentation fault), muestra en qué línea
    parser = argparse.ArgumentParser()
    parser.add_argument("--forzar", action="store_true")
    args = parser.parse_args()

    print("Generando audios (necesita internet la primera vez)...")
    generar_audios(DIR_VOZ, CONFIG.voz_tts, forzar=args.forzar)

    palabra = elegir_palabras(1)[0] if CONFIG.palabra_clave else None
    voz = Voz(DIR_VOZ)
    print("Reproduciendo la primera pregunta por el altavoz...")
    if palabra:
        voz.decir("pregunta_1")
        voz.decir(f"palabra_{palabra}")
    else:
        voz.decir("pregunta_frase_1")

    escucha = Escucha(CONFIG.idioma_voz, CONFIG.microfono_indice)
    dispositivo = escucha.indice if escucha.indice is not None else "predeterminado"
    print(f"Micrófono: {dispositivo} · volumen mínimo para considerar voz: {escucha.umbral:.0f}")
    pedido = palabra if palabra else "estoy bien"
    print(f"Diga «{pedido}» (tiene 8 segundos)...")
    texto = escucha.escuchar(8)
    if texto is None:
        print("No se escuchó nada. Pruebe los micrófonos con `python scripts/probar_microfono.py` "
              "y ponga el que funcione en MICROFONO_INDICE.")
    elif texto == "":
        print("Se escuchó algo, pero no se entendió (o no hay internet para el reconocimiento). Repita más cerca.")
    else:
        print(f"Se entendió: «{texto}» → interpretación: {interpretar(texto, palabra)}")
