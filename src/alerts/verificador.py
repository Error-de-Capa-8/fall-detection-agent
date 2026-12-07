"""Verificación por voz (Capa 2): pregunta hasta N veces si la persona está bien.

Corre en un hilo aparte para no detener la cámara. Termina con uno de tres
resultados: "bien" (canceló por voz o con el botón), "ayuda" (pidió ayuda) o
"sin_respuesta".

Con palabra clave (por defecto), cada pregunta termina con una palabra al azar
(«Si estás bien, di esta palabra: naranja») y solo esa palabra cancela. Así la
televisión u otras voces del cuarto no pueden cancelar una caída real.
"""
from __future__ import annotations

import random
import threading
import time

from src.alerts.escucha import Escucha, interpretar
from src.alerts.voz import PREGUNTAS_FRASE, PREGUNTAS_PALABRA, Voz, elegir_palabras


class Verificador(threading.Thread):
    def __init__(
        self,
        voz: Voz,
        escucha: Escucha | None,
        intentos: int,
        espera_s: float,
        cancelado: threading.Event,
        usar_palabra: bool = True,
        rng: random.Random | None = None,
    ) -> None:
        super().__init__(daemon=True)
        self.voz = voz
        self.escucha = escucha
        self.intentos = intentos
        self.espera_s = espera_s
        self.cancelado = cancelado
        self.usar_palabra = usar_palabra
        self.rng = rng
        self.resultado: str | None = None
        self.ultimo_texto = ""
        self.palabra: str | None = None  # palabra que se pide ahora (la interfaz la muestra)

    def run(self) -> None:
        try:
            self.resultado = self._verificar()
        except Exception as error:  # ante cualquier fallo, mejor avisar al cuidador
            print(f"[verificador] Error: {error}")
            self.resultado = "sin_respuesta"

    def _verificar(self) -> str:
        preguntas = PREGUNTAS_PALABRA if self.usar_palabra else PREGUNTAS_FRASE
        palabras = elegir_palabras(self.intentos, self.rng) if self.usar_palabra else [None] * self.intentos
        for intento in range(self.intentos):
            if self.cancelado.is_set():
                return "bien"
            self.palabra = palabras[intento]
            self.voz.decir(preguntas[min(intento, len(preguntas) - 1)])
            if self.palabra:
                self.voz.decir(f"palabra_{self.palabra}")
                self.voz.decir(f"palabra_{self.palabra}")
            fin = time.monotonic() + self.espera_s
            while time.monotonic() < fin:
                if self.cancelado.is_set():
                    return "bien"
                if self.escucha is None:
                    time.sleep(0.1)
                    continue
                restante = fin - time.monotonic()
                # Escucha en tramos cortos para revisar el botón con frecuencia.
                texto = self.escucha.escuchar(min(2.0, max(0.5, restante)))
                if texto:
                    self.ultimo_texto = texto
                    print(f"[verificador] Escuché: «{texto}»")
                    respuesta = interpretar(texto, self.palabra)
                    if respuesta:
                        return respuesta
                    if self.palabra:
                        print(f"[verificador] No dijo la palabra «{self.palabra}»: no se cancela.")
        return "bien" if self.cancelado.is_set() else "sin_respuesta"
