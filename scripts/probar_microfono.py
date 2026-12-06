"""Mide qué tan fuerte llega la voz a cada micrófono, para elegir MICROFONO_INDICE.

Por cada micrófono graba 2 s de silencio y luego unos segundos mientras usted habla.
Lo que importa no es el volumen, sino cuánto sobresale la voz sobre el ruido de fondo:
un micrófono con mucho ruido constante parece «fuerte» pero el reconocedor no distingue la voz.

Uso:
    python scripts/probar_microfono.py              # prueba todos los micrófonos
    python scripts/probar_microfono.py pipewire     # prueba solo los que contengan ese nombre
    python scripts/probar_microfono.py 5            # prueba solo ese número
"""
import argparse

import numpy as np

import _raiz  # noqa: F401

from src.alerts.escucha import sin_avisos_de_audio

FRAMES = 1024


def grabar(pa, pyaudio, indice: int, segundos: float) -> np.ndarray:
    info = pa.get_device_info_by_index(indice)
    tasa = int(info["defaultSampleRate"])
    with sin_avisos_de_audio():
        stream = pa.open(format=pyaudio.paInt16, channels=1, rate=tasa, input=True,
                         input_device_index=indice, frames_per_buffer=FRAMES)
    try:
        bloques = [stream.read(FRAMES, exception_on_overflow=False) for _ in range(int(tasa / FRAMES * segundos))]
    finally:
        stream.stop_stream()
        stream.close()
    return np.frombuffer(b"".join(bloques), dtype=np.int16).astype(float)


def nivel(x: np.ndarray) -> float:
    """Volumen medio (RMS) sin la componente constante, que no es sonido sino un desfase del micrófono."""
    if len(x) == 0:
        return 0.0
    x = x - x.mean()
    return float(np.sqrt(np.mean(x ** 2)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("filtro", nargs="?", default="", help="número o parte del nombre del micrófono")
    parser.add_argument("--segundos", type=float, default=3.0)
    args = parser.parse_args()

    import pyaudio

    with sin_avisos_de_audio():
        pa = pyaudio.PyAudio()
    try:
        entradas = []
        for i in range(pa.get_device_count()):
            info = pa.get_device_info_by_index(i)
            if info["maxInputChannels"] > 0:
                entradas.append((i, info["name"]))

        print("Micrófonos disponibles:")
        for i, nombre in entradas:
            print(f"  {i:2d}  {nombre}")

        filtro = args.filtro.strip().lower()
        if filtro.isdigit():
            elegidos = [(i, n) for i, n in entradas if i == int(filtro)]
        else:
            elegidos = [(i, n) for i, n in entradas if filtro in n.lower()]
        if not elegidos:
            raise SystemExit(f"Ningún micrófono coincide con «{args.filtro}».")

        resultados = []
        for i, nombre in elegidos:
            print(f"\n[{i}] {nombre}")
            try:
                input("    1) Presione Enter y quédese EN SILENCIO 2 s...")
                silencio = nivel(grabar(pa, pyaudio, i, 2.0))
                input(f"    2) Presione Enter y diga «estoy bien» varias veces durante {args.segundos:.0f} s...")
                voz = nivel(grabar(pa, pyaudio, i, args.segundos))
            except Exception as error:
                print(f"    No se pudo abrir: {error}")
                continue
            relacion = voz / max(silencio, 1.0)
            print(f"    ruido de fondo {silencio:6.0f} · con voz {voz:6.0f} · la voz sobresale x{relacion:4.1f}  "
                  f"{'#' * int(min(40, relacion * 4))}")
            resultados.append((relacion, voz, i, nombre))
    finally:
        pa.terminate()

    utiles = [r for r in resultados if r[1] >= 300]  # con voz casi en cero, el micrófono no escucha
    if not utiles:
        print("\nNingún micrófono captó la voz. Revise Configuración → Sonido → Entrada (silenciado o volumen bajo).")
        return
    relacion, _, i, nombre = max(utiles)
    print("\nRegla práctica: la voz debe sobresalir al menos x3 sobre el ruido de fondo; x1 = solo ruido.")
    print(f"El mejor: [{i}] {nombre} (la voz sobresale x{relacion:.1f}).")
    if relacion < 3:
        print("Es bajo: baje el volumen de entrada en Configuración → Sonido o acérquese al micrófono.")
    print("Póngalo en .env con su nombre (no cambia al conectar dispositivos, el número sí):")
    print(f"    MICROFONO_INDICE={nombre}")


if __name__ == "__main__":
    main()
