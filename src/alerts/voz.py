"""Voz para preguntar (altavoz del computador).

Los audios se generan UNA sola vez con edge-tts (necesita internet) y se guardan
como .wav. Durante la ejecución solo se reproducen, así no se gasta red ni CPU.
"""
from __future__ import annotations

import hashlib
import random
import subprocess
import sys
from pathlib import Path

# Palabras clave para cancelar (una distinta en cada pregunta). Solo se cancela si la persona dice
# la palabra que se le pidió: la televisión u otra conversación casi nunca la dicen justo en ese
# momento. Son palabras comunes, fáciles de reconocer y que no se parecen entre sí.
PALABRAS_CLAVE = [
    "naranja", "manzana", "guitarra", "ventana", "elefante", "chocolate",
    "mariposa", "tortuga", "zapato", "paraguas", "caballo", "sombrero",
]

FRASES = {
    # Preguntas con palabra clave (por defecto): después de cada una se dice la palabra dos veces.
    "pregunta_1": "Hola. Detecté una posible caída. ¿Estás bien? Si estás bien, di esta palabra:",
    "pregunta_2": "¿Me escuchas? Si estás bien, di esta palabra, o presiona el botón en la pantalla:",
    "pregunta_3": "Último intento. Si no respondes, avisaré a tu cuidador. Si estás bien, di esta palabra:",
    # Preguntas sin palabra clave (PALABRA_CLAVE=0 en .env): se cancela con una frase completa.
    "pregunta_frase_1": "Hola. Detecté una posible caída. ¿Estás bien? Si estás bien, di: estoy bien.",
    "pregunta_frase_2": "¿Me escuchas? Si estás bien, di: estoy bien, o presiona el botón en la pantalla.",
    "pregunta_frase_3": "Último intento. Si estás bien, di: estoy bien. Si no respondes, avisaré a tu cuidador.",
    "cancelado": "Entendido. Me alegra que estés bien. Sigo atento.",
    "alerta": "No recibí respuesta. Estoy avisando a tu cuidador.",
    **{f"palabra_{p}": f"{p}." for p in PALABRAS_CLAVE},
}
PREGUNTAS_PALABRA = ["pregunta_1", "pregunta_2", "pregunta_3"]
PREGUNTAS_FRASE = ["pregunta_frase_1", "pregunta_frase_2", "pregunta_frase_3"]


def elegir_palabras(n: int, rng: random.Random | None = None) -> list[str]:
    """n palabras clave distintas al azar (si se piden más que las disponibles, se repiten)."""
    rng = rng or random.Random()
    elegidas = []
    while len(elegidas) < n:
        elegidas += rng.sample(PALABRAS_CLAVE, min(n - len(elegidas), len(PALABRAS_CLAVE)))
    return elegidas


def ruta_audio(directorio: Path, clave: str) -> Path:
    """El nombre lleva un resumen del texto: si se cambia una frase, su audio se vuelve a generar."""
    resumen = hashlib.sha1(FRASES.get(clave, clave).encode("utf-8")).hexdigest()[:8]
    return directorio / f"{clave}_{resumen}.wav"


def audios_faltantes(directorio: Path) -> list[str]:
    return [c for c in FRASES if not ruta_audio(directorio, c).exists()]


def generar_audios(directorio: Path, voz: str, forzar: bool = False) -> None:
    """Genera los .wav con edge-tts. Requiere internet solo esta vez."""
    import asyncio

    import edge_tts
    import imageio_ffmpeg

    directorio.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    for clave, texto in FRASES.items():
        wav = ruta_audio(directorio, clave)
        if wav.exists() and not forzar:
            continue
        mp3 = wav.with_suffix(".mp3")
        asyncio.run(edge_tts.Communicate(texto, voz).save(str(mp3)))
        subprocess.run(
            [ffmpeg, "-y", "-loglevel", "error", "-i", str(mp3), "-ac", "1", "-ar", "22050", str(wav)],
            check=True,
        )
        mp3.unlink(missing_ok=True)
        print(f"  audio listo: {wav.name}")


class Voz:
    def __init__(self, directorio: Path) -> None:
        self.directorio = directorio

    def decir(self, clave: str) -> None:
        """Reproduce la frase y espera a que termine."""
        ruta = ruta_audio(self.directorio, clave)
        if not ruta.exists():
            print(f"[voz] Falta {ruta.name}; texto: {FRASES.get(clave, clave)}")
            return
        if sys.platform == "win32":
            import winsound

            winsound.PlaySound(str(ruta), winsound.SND_FILENAME)
        else:
            # Linux: PipeWire (pw-play) y PulseAudio (paplay) usan la salida de audio del escritorio;
            # aplay (ALSA) queda de respaldo. macOS: afplay.
            for reproductor in (["pw-play"], ["paplay"], ["aplay", "-q"], ["afplay"]):
                try:
                    subprocess.run([*reproductor, str(ruta)], check=True)
                    return
                except (FileNotFoundError, subprocess.CalledProcessError):
                    continue
            print(f"[voz] {FRASES.get(clave, clave)}")
