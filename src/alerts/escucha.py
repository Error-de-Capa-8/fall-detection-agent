"""Escucha de la respuesta (micrófono del computador).

Solo se activa durante la verificación. El reconocimiento usa el servicio
gratuito de Google a través de SpeechRecognition, así que necesita internet;
si falla, la persona puede cancelar con el botón o la tecla C.
"""
from __future__ import annotations

import re
import unicodedata

FRASES_AYUDA = ["ayuda", "auxilio", "socorro", "no estoy bien", "me cai", "me duele"]
FRASES_BIEN = ["estoy bien", "todo bien", "bien", "si", "tranquilo", "no paso nada", "no pasa nada", "cancelar"]


def normalizar(texto: str) -> str:
    sin_tildes = unicodedata.normalize("NFD", texto.lower())
    sin_tildes = "".join(c for c in sin_tildes if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-zñ ]+", " ", sin_tildes).strip()


def interpretar(texto: str) -> str | None:
    """Devuelve "ayuda", "bien" o None. Se revisa primero la ayuda: «no estoy bien» contiene «bien»."""
    n = f" {normalizar(texto)} "
    if any(f" {f} " in n for f in FRASES_AYUDA):
        return "ayuda"
    if any(f" {f} " in n for f in FRASES_BIEN):
        return "bien"
    return None


class Escucha:
    def __init__(self, idioma: str, indice_microfono: int | None = None) -> None:
        import speech_recognition as sr

        self._sr = sr
        self.idioma = idioma
        self.reconocedor = sr.Recognizer()
        self.reconocedor.dynamic_energy_threshold = True
        self.microfono = sr.Microphone(device_index=indice_microfono)
        with self.microfono as fuente:  # mide el ruido del cuarto una vez
            self.reconocedor.adjust_for_ambient_noise(fuente, duration=1.0)
        self._aviso_red = False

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
