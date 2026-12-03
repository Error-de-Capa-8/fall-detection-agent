"""Muestra qué cámaras ve el computador, para saber el índice del celular (DroidCam).

Uso: python scripts/listar_camaras.py
"""
import _raiz  # noqa: F401

from src.vision.camara import listar_camaras

if __name__ == "__main__":
    camaras = listar_camaras()
    if not camaras:
        print("No se encontró ninguna cámara. ¿Está abierto el cliente de DroidCam y conectado el cable?")
    for indice, ancho, alto in camaras:
        print(f"Cámara {indice}: {ancho}x{alto}")
    print("\nAbra DroidCam y vuelva a correr este script: el índice que aparece de más es el del celular.")
    print("Escríbalo en .env como CAMARA_INDICE=<índice>.")
