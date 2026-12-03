"""Verificación por voz (Capa 2): pregunta hasta N veces si la persona está bien.

Corre en un hilo aparte para no detener la cámara. Termina con uno de tres
resultados: "bien" (canceló por voz o con el botón), "ayuda" (pidió ayuda) o
"sin_respuesta".
"""
from __future__ import annotations

import threading
import time

from src.alerts.escucha import Escucha, interpretar
from src.alerts.voz import FRASES, Voz


class Verificador(threading.Thread):
    def __init__(
        self,
        voz: Voz,
        escucha: Escucha | None,
        intentos: int,
        espera_s: float,
        cancelado: threading.Event,
    ) -> None:
        super().__init__(daemon=True)
        self.voz = voz
        self.escucha = escucha
        self.intentos = intentos
        self.espera_s = espera_s
        self.cancelado = cancelado
        self.resultado: str | None = None
        self.ultimo_texto = ""

    def run(self) -> None:
        try:
            self.resultado = self._verificar()
        except Exception as error:  # ante cualquier fallo, mejor avisar al cuidador
            print(f"[verificador] Error: {error}")
            self.resultado = "sin_respuesta"

    def _verificar(self) -> str:
        preguntas = [c for c in FRASES if c.startswith("pregunta_")]
        for intento in range(self.intentos):
            if self.cancelado.is_set():
                return "bien"
            self.voz.decir(preguntas[min(intento, len(preguntas) - 1)])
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
                    respuesta = interpretar(texto)
                    if respuesta:
                        return respuesta
        return "bien" if self.cancelado.is_set() else "sin_respuesta"
