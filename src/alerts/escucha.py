"""Escucha de la respuesta (micrófono del computador).

Solo se activa durante la verificación. El reconocimiento usa el servicio
gratuito de Google a través de SpeechRecognition, así que necesita internet;
si falla, la persona puede cancelar con el botón o la tecla C.
"""
from __future__ import annotations

import contextlib
import os
import re
import sys
import unicodedata

FRASES_AYUDA = [
    "ayuda", "ayudame", "ayudenme", "auxilio", "socorro", "no estoy bien", "no me siento bien",
    "me siento mal", "estoy mal", "me cai", "me duele", "me lastime",
]
# Solo frases completas. Palabras sueltas como «sí» o «bien» las dice cualquier televisor o
# conversación y podían cancelar una caída real.
FRASES_BIEN = ["estoy bien", "todo bien", "todo esta bien", "no me paso nada", "no paso nada", "no pasa nada"]


def normalizar(texto: str) -> str:
    sin_tildes = unicodedata.normalize("NFD", texto.lower())
    sin_tildes = "".join(c for c in sin_tildes if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-zñ ]+", " ", sin_tildes).strip()


def interpretar(texto: str, palabra: str | None = None) -> str | None:
    """Devuelve "ayuda", "bien" o None.

    Siempre se revisa primero la ayuda («no estoy bien» contiene «estoy bien»): ante la duda,
    es mejor avisar al cuidador que cancelar una caída real.
    Con `palabra` (la palabra clave de la pregunta), solo cancela si se oye esa palabra, así la
    televisión u otra conversación no cancelan la alerta. Sin palabra, exige una frase completa.
    """
    n = f" {normalizar(texto)} "
    if any(f" {f} " in n for f in FRASES_AYUDA):
        return "ayuda"
    if palabra is not None:
        return "bien" if f" {normalizar(palabra)} " in n else None
    if any(f" {f} " in n for f in FRASES_BIEN):
        return "bien"
    return None


@contextlib.contextmanager
def sin_avisos_de_audio():
    """En Linux, ALSA y JACK llenan la terminal de avisos inofensivos cuando PortAudio se inicia o
    abre un dispositivo. Se usa SOLO alrededor de esas llamadas cortas: mientras está activo, todo
    lo que el proceso escriba en stderr (de cualquier hilo, incluido faulthandler) se pierde."""
    if not sys.platform.startswith("linux"):
        yield
        return
    try:
        fd = sys.stderr.fileno()
    except (AttributeError, OSError, ValueError):  # stderr sin descriptor (por ejemplo en pytest)
        yield
        return
    sys.stderr.flush()
    copia = os.dup(fd)
    nulo = os.open(os.devnull, os.O_WRONLY)
    os.dup2(nulo, fd)
    os.close(nulo)
    try:
        yield
    finally:
        sys.stderr.flush()
        os.dup2(copia, fd)
        os.close(copia)


_PYAUDIO = None


def pyaudio_compartido():
    """Una sola instancia de PyAudio (PortAudio) para toda la sesión.

    SpeechRecognition inicia y cierra PortAudio cada vez que abre el micrófono. En Linux cada
    inicio prueba JACK y ALSA, y repetirlo muchas veces puede terminar en «Segmentation fault».
    Además, la lista de dispositivos puede cambiar entre un inicio y otro (13 o 14 micrófonos),
    así que el número encontrado por nombre podía apuntar a otro dispositivo.
    """
    global _PYAUDIO
    if _PYAUDIO is None:
        import pyaudio

        with sin_avisos_de_audio():
            _PYAUDIO = pyaudio.PyAudio()
    return _PYAUDIO


def nombres_microfonos() -> list[str]:
    pa = pyaudio_compartido()
    return [pa.get_device_info_by_index(i).get("name") for i in range(pa.get_device_count())]


def microfonos() -> list[tuple[int, str]]:
    """(número, nombre) de los dispositivos que pueden grabar (con canales de entrada)."""
    pa = pyaudio_compartido()
    salida = []
    for i in range(pa.get_device_count()):
        info = pa.get_device_info_by_index(i)
        if (info.get("maxInputChannels") or 0) > 0:
            salida.append((i, info.get("name") or ""))
    return salida


def resolver_microfono(valor: str | int | None) -> int | None:
    """MICROFONO_INDICE puede ser un número o parte del nombre del micrófono (por ejemplo "Mic1"
    o "pipewire"). En Linux los números cambian al conectar dispositivos; el nombre no."""
    if valor is None or str(valor).strip() == "":
        return None
    valor = str(valor).strip()
    if valor.isdigit():
        return int(valor)
    # Solo dispositivos de entrada: un nombre como «pipewire» o «HiFi» también puede ser un parlante.
    for i, nombre in microfonos():
        if valor.lower() in nombre.lower():
            return i
    raise ValueError(
        f"No hay ningún micrófono cuyo nombre contenga «{valor}». "
        "Vea los disponibles con `python scripts/probar_microfono.py`."
    )


class _SinDesfase:
    """Envuelve el flujo del micrófono y le quita la componente constante (desfase DC).

    Algunos micrófonos digitales de portátil entregan la señal corrida: en silencio no marcan 0
    sino un valor fijo. SpeechRecognition cuenta ese valor como volumen, así que el «ruido de fondo»
    parece alto y la voz nunca lo supera. Restar la media móvil lo corrige sin afectar la voz.
    """

    def __init__(self, flujo) -> None:
        self._flujo = flujo
        self._media: float | None = None

    def read(self, n: int) -> bytes:
        import numpy as np

        datos = self._flujo.read(n)
        x = np.frombuffer(datos, dtype=np.int16).astype(np.float32)
        if len(x) == 0:
            return datos
        media = float(x.mean())
        self._media = media if self._media is None else 0.9 * self._media + 0.1 * media
        return np.clip(x - self._media, -32768, 32767).astype(np.int16).tobytes()

    def close(self) -> None:
        self._flujo.close()


def _microfono_sin_desfase(sr):
    class MicrofonoSinDesfase(sr.Microphone):
        """Micrófono que usa la instancia compartida de PyAudio (no la inicia ni la cierra cada vez)
        y le quita el desfase DC a la señal."""

        def __init__(self, device_index: int | None = None, sample_rate: int | None = None,
                     chunk_size: int = 1024) -> None:
            # Igual que sr.Microphone.__init__, pero con la instancia compartida: así el número del
            # micrófono se valida contra la MISMA lista de dispositivos con que se buscó por nombre.
            self.pyaudio_module = self.get_pyaudio()
            pa = pyaudio_compartido()
            cuantos = pa.get_device_count()
            if device_index is not None and not 0 <= device_index < cuantos:
                raise ValueError(f"No existe el micrófono {device_index} (hay {cuantos} dispositivos). "
                                 "Use el nombre en MICROFONO_INDICE, por ejemplo Mic1.")
            if sample_rate is None:
                info = (pa.get_device_info_by_index(device_index) if device_index is not None
                        else pa.get_default_input_device_info())
                sample_rate = int(info["defaultSampleRate"])
            self.device_index = device_index
            self.format = self.pyaudio_module.paInt16  # 16 bits
            self.SAMPLE_WIDTH = self.pyaudio_module.get_sample_size(self.format)
            self.SAMPLE_RATE = sample_rate
            self.CHUNK = chunk_size
            self.audio = None
            self.stream = None

        def __enter__(self):
            assert self.stream is None, "el micrófono ya está abierto"
            self.audio = pyaudio_compartido()
            with sin_avisos_de_audio():  # solo al abrir: aquí es donde ALSA/JACK escriben avisos
                flujo = self.audio.open(
                    input_device_index=self.device_index, channels=1, format=self.format,
                    rate=self.SAMPLE_RATE, frames_per_buffer=self.CHUNK, input=True,
                )
            self.stream = sr.Microphone.MicrophoneStream(flujo)
            if self.SAMPLE_WIDTH == 2:  # audio de 16 bits
                self.stream = _SinDesfase(self.stream)
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            try:
                if self.stream is not None:
                    self.stream.close()
            finally:
                self.stream = None  # PortAudio queda abierto para la próxima vez

    return MicrofonoSinDesfase


class Escucha:
    def __init__(self, idioma: str, microfono: str | int | None = None) -> None:
        import speech_recognition as sr

        self._sr = sr
        self.idioma = idioma
        self.reconocedor = sr.Recognizer()
        self.reconocedor.dynamic_energy_threshold = True
        self.indice = resolver_microfono(microfono)
        self.microfono = _microfono_sin_desfase(sr)(device_index=self.indice)
        with self.microfono as fuente:  # mide el ruido del cuarto una vez
            self.reconocedor.adjust_for_ambient_noise(fuente, duration=1.0)
        self._aviso_red = False

    @property
    def umbral(self) -> float:
        """Volumen mínimo que el reconocedor considera voz (se ajusta al ruido del cuarto)."""
        return float(self.reconocedor.energy_threshold)

    def escuchar(self, max_espera_s: float) -> str | None:
        """Espera hasta `max_espera_s` a que alguien hable. None = silencio; "" = no se entendió."""
        sr = self._sr
        try:
            with self.microfono as fuente:
                audio = self.reconocedor.listen(fuente, timeout=max_espera_s, phrase_time_limit=4)
        except sr.WaitTimeoutError:
            return None
        try:
            return self.reconocedor.recognize_google(audio, language=self.idioma)
        except sr.UnknownValueError:
            return ""
        except sr.RequestError as error:
            if not self._aviso_red:
                print(f"[escucha] Sin servicio de reconocimiento ({error}). Use el botón o la tecla C.")
                self._aviso_red = True
            return ""
