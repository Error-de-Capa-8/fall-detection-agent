"""Aplicación principal: el agente de detección de caídas.

Ejecutar desde la raíz del repositorio:

    python -m src.app

Estados del agente (Semanas 1 y 2: agente basado en modelo):
    MONITOREO → CONFIRMANDO → VERIFICANDO → ALERTA → COOLDOWN → MONITOREO

    CONFIRMANDO: el modelo vio una posible caída; se espera CONFIRMAR_S segundos y se
    mira la postura. Si el torso sigue erguido (se sentó, se agachó), se descarta y se
    vuelve a MONITOREO sin preguntar. Si quedó inclinado o salió del cuadro, se pregunta.

Teclas en la ventana:
    C  cancelar la verificación («estoy bien»), igual que el botón en pantalla
    P  simular una detección para probar la voz y Telegram sin caerse
    Q  salir
"""
from __future__ import annotations

import argparse
import threading
import time
import unicodedata
from datetime import datetime

import cv2
import numpy as np

from src.alerts import telegram
from src.alerts.escucha import Escucha
from src.alerts.verificador import Verificador
from src.alerts.voz import Voz, audios_faltantes, generar_audios
from src.config import (
    CONFIG,
    DIR_CLIPS,
    DIR_VOZ,
    RUTA_LOG_ALERTAS,
    RUTA_MODELO,
    RUTA_MODELO_POSE,
)
from src.ml.detector import DetectorCaidas, VentanaDeslizante
from src.ml.variables import angulo_torso
from src.vision.buffer import BufferVideo, GrabacionEvento, exportar_mp4
from src.vision.camara import Camara
from src.vision.pose import DetectorPose, dibujar_esqueleto

MONITOREO, CONFIRMANDO, VERIFICANDO, ALERTA, COOLDOWN = (
    "MONITOREO", "CONFIRMANDO", "VERIFICANDO", "ALERTA", "COOLDOWN"
)
COLOR_ESTADO = {
    MONITOREO: (80, 170, 60),
    CONFIRMANDO: (0, 220, 220),
    VERIFICANDO: (0, 170, 255),
    ALERTA: (40, 40, 220),
    COOLDOWN: (160, 120, 60),
}
NOMBRE_VENTANA = "Deteccion de caidas"


def _ascii(texto: str) -> str:
    """OpenCV no dibuja tildes: se quitan antes de escribir en la imagen."""
    return unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()


class Aplicacion:
    def __init__(self, args: argparse.Namespace) -> None:
        cfg = CONFIG
        self.cfg = cfg
        self.sin_telegram = args.sin_telegram

        self.detector = DetectorCaidas(
            RUTA_MODELO, cfg.ventana_s, cfg.post_s, args.umbral or cfg.umbral_manual
        )
        print(f"Modelo: {self.detector.nombre} · umbral {self.detector.umbral:.2f}")

        self.pose = DetectorPose(RUTA_MODELO_POSE)
        indice = cfg.camara_indice if args.camara is None else args.camara
        self.camara = Camara(indice, cfg.ancho_proceso)
        self.buffer = BufferVideo(cfg.buffer_s)
        self.ventana = VentanaDeslizante(self.detector.ventana_s)

        if audios_faltantes(DIR_VOZ):
            print("Generando los audios de las preguntas (solo la primera vez, necesita internet)...")
            try:
                generar_audios(DIR_VOZ, cfg.voz_tts)
            except Exception as error:
                print(f"[voz] No se pudieron generar los audios: {error}. Se mostrará el texto.")
        self.voz = Voz(DIR_VOZ)

        self.escucha = None
        if not args.sin_microfono:
            try:
                self.escucha = Escucha(cfg.idioma_voz, cfg.microfono_indice)
                print(f"Micrófono listo (dispositivo {self.escucha.indice if self.escucha.indice is not None else 'predeterminado'}).")
            except Exception as error:
                print(f"[escucha] Micrófono no disponible ({error}). Se cancelará solo con el botón o la tecla C.")

        self.telegram_listo = bool(cfg.telegram_token and cfg.telegram_chat_id) and not self.sin_telegram
        if not self.telegram_listo:
            print("[alerta] Telegram desactivado o sin configurar: los clips se guardarán en temp/clips.")

        # Estado del agente
        self.estado = MONITOREO
        self.prob: float | None = None
        self.prob_evento = 0.0
        self.t_candidato = 0.0
        self.prob_candidato = 0.0
        self.t_ultima_pred = 0.0
        self.grabacion: GrabacionEvento | None = None
        self.verificador: Verificador | None = None
        self.cancelado = threading.Event()
        self.hilo_alerta: threading.Thread | None = None
        self.motivo = ""
        self.fin_cooldown = 0.0
        self.mensaje = "Monitoreando"
        self.boton = (0, 0, 0, 0)
        self._fps = 0.0

        cv2.namedWindow(NOMBRE_VENTANA, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(NOMBRE_VENTANA, self._clic)

    # ------------------------------------------------------------ eventos
    def _clic(self, evento, x, y, _flags, _param) -> None:
        x1, y1, x2, y2 = self.boton
        if evento == cv2.EVENT_LBUTTONDOWN and self.estado == VERIFICANDO and x1 <= x <= x2 and y1 <= y <= y2:
            self.cancelado.set()

    def _iniciar_confirmacion(self, t: float, prob: float) -> None:
        self.t_candidato = t
        self.prob_candidato = prob
        self.estado = CONFIRMANDO
        self.mensaje = f"Posible caida (P={prob:.2f}). Revisando la postura..."

    def _confirmar_postura(self, t: float, aspecto: float) -> None:
        """Decide si la posible caída fue real mirando el torso en la segunda mitad de la espera."""
        tiempos, esqueletos = self.ventana.arreglos()
        desde = t - self.cfg.confirmar_s / 2
        angulos = angulo_torso(esqueletos[tiempos >= desde], aspecto) if len(tiempos) else np.empty(0)
        angulos = angulos[np.isfinite(angulos)]
        hora = f"{datetime.now():%H:%M:%S}"
        if len(angulos) < 3:
            # No se ve bien a la persona: pudo caer fuera del cuadro o quedar tapada. Mejor preguntar.
            print(f"[{hora}] Posible caída y la persona no se ve bien: se pregunta por si acaso.")
            self._iniciar_verificacion(t, self.prob_candidato)
            return
        inclinacion = float(np.median(angulos))
        if inclinacion >= self.cfg.angulo_suelo:
            print(f"[{hora}] Torso inclinado {inclinacion:.0f}°: se confirma la posible caída.")
            self._iniciar_verificacion(t, self.prob_candidato)
        else:
            print(f"[{hora}] Descartada (P={self.prob_candidato:.2f}): torso erguido, {inclinacion:.0f}°.")
            self._volver_a_monitoreo(f"Descartada: torso erguido ({inclinacion:.0f} grados)")

    def _iniciar_verificacion(self, t: float, prob: float) -> None:
        self.prob_evento = prob
        self.grabacion = GrabacionEvento(self.buffer.congelar(), t + self.cfg.post_evento_s)
        self.cancelado.clear()
        self.verificador = Verificador(
            self.voz, self.escucha, self.cfg.intentos, self.cfg.espera_respuesta_s, self.cancelado,
            usar_palabra=self.cfg.palabra_clave,
        )
        self.verificador.start()
        self.estado = VERIFICANDO
        self.mensaje = f"Posible caida (P={prob:.2f}). Preguntando..."
        print(f"[{datetime.now():%H:%M:%S}] Posible caída, P={prob:.2f}. Verificando por voz.")

    def _tarea_alerta(self, frames, motivo: str, prob: float) -> None:
        threading.Thread(target=self.voz.decir, args=("alerta",), daemon=True).start()
        ahora = datetime.now()
        ruta = DIR_CLIPS / f"caida_{ahora:%Y%m%d_%H%M%S}.mp4"
        texto = f"⚠️ Posible caída detectada\n{ahora:%Y-%m-%d %H:%M:%S}\nMotivo: {motivo}\nP(caída) = {prob:.2f}"
        try:
            exportar_mp4(frames, ruta)
        except Exception as error:
            print(f"[alerta] No se pudo exportar el clip: {error}")
            ruta = None

        if self.telegram_listo:
            try:
                if ruta:
                    telegram.enviar_video(self.cfg.telegram_token, self.cfg.telegram_chat_id, ruta, texto)
                else:
                    telegram.enviar_mensaje(self.cfg.telegram_token, self.cfg.telegram_chat_id, texto)
                resultado = "Alerta enviada por Telegram"
            except Exception as error:
                print(f"[alerta] Falló el envío del video: {error}")
                try:
                    telegram.enviar_mensaje(
                        self.cfg.telegram_token, self.cfg.telegram_chat_id, texto + "\n(no se pudo adjuntar el video)"
                    )
                    resultado = "Alerta enviada por Telegram (sin video)"
                except Exception as error2:
                    resultado = f"No se pudo enviar la alerta: {error2}"
        else:
            resultado = f"Alerta guardada en {ruta}" if ruta else "Alerta registrada (sin clip)"

        RUTA_LOG_ALERTAS.parent.mkdir(parents=True, exist_ok=True)
        with open(RUTA_LOG_ALERTAS, "a", encoding="utf-8") as log:
            log.write(f"{ahora:%Y-%m-%d %H:%M:%S}\t{motivo}\tP={prob:.2f}\t{resultado}\t{ruta or ''}\n")
        print(f"[alerta] {resultado}")
        self.mensaje = resultado

    def _volver_a_monitoreo(self, mensaje: str) -> None:
        self.estado = MONITOREO
        self.ventana.limpiar()  # evita que la misma ventana vuelva a disparar
        self.grabacion = None
        self.verificador = None
        self.hilo_alerta = None
        self.mensaje = mensaje

    # ------------------------------------------------------------ máquina de estados
    def _actualizar(self, t: float, aspecto: float) -> None:
        if self.estado == MONITOREO:
            if t - self.t_ultima_pred >= self.cfg.paso_s:
                self.t_ultima_pred = t
                self.prob = self.detector.probabilidad(*self.ventana.arreglos(), aspecto)
                if self.prob is not None and self.prob >= self.detector.umbral:
                    if self.cfg.confirmar_s > 0:
                        self._iniciar_confirmacion(t, self.prob)
                    else:
                        self._iniciar_verificacion(t, self.prob)

        elif self.estado == CONFIRMANDO:
            if t - self.t_ultima_pred >= self.cfg.paso_s:
                self.t_ultima_pred = t
                self.prob = self.detector.probabilidad(*self.ventana.arreglos(), aspecto)
                if self.prob is not None:
                    self.prob_candidato = max(self.prob_candidato, self.prob)
            if t - self.t_candidato >= self.cfg.confirmar_s:
                self._confirmar_postura(t, aspecto)

        elif self.estado == VERIFICANDO and not self.verificador.is_alive():
            resultado = self.verificador.resultado
            if resultado == "bien":
                threading.Thread(target=self.voz.decir, args=("cancelado",), daemon=True).start()
                print(f"[{datetime.now():%H:%M:%S}] La persona confirmó que está bien.")
                self._volver_a_monitoreo("La persona respondio que esta bien")
            else:
                self.motivo = "La persona pidió ayuda" if resultado == "ayuda" else (
                    f"Sin respuesta tras {self.cfg.intentos} preguntas"
                )
                self.estado = ALERTA
                self.mensaje = "Enviando alerta..."

        elif self.estado == ALERTA:
            if self.hilo_alerta is None:
                # Espera a que termine la grabación posterior al evento (unos segundos).
                if self.grabacion.completa or t > self.grabacion.hasta_t + 1:
                    frames = list(self.grabacion.frames)
                    self.hilo_alerta = threading.Thread(
                        target=self._tarea_alerta, args=(frames, self.motivo, self.prob_evento), daemon=True
                    )
                    self.hilo_alerta.start()
            elif not self.hilo_alerta.is_alive():
                self.estado = COOLDOWN
                self.fin_cooldown = t + self.cfg.cooldown_s

        elif self.estado == COOLDOWN and t >= self.fin_cooldown:
            self._volver_a_monitoreo("Monitoreando")

    # ------------------------------------------------------------ interfaz
    def _dibujar_panel(self, img: np.ndarray, t: float) -> None:
        alto, ancho = img.shape[:2]
        cv2.rectangle(img, (0, 0), (ancho, 62), (30, 30, 30), -1)
        color = COLOR_ESTADO[self.estado]
        etiqueta = self.estado
        if self.estado == COOLDOWN:
            etiqueta += f" ({max(0, int(self.fin_cooldown - t))} s)"
        cv2.putText(img, etiqueta, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # Barra de probabilidad con la marca del umbral
        x0, y0, largo = ancho - 230, 12, 210
        cv2.rectangle(img, (x0, y0), (x0 + largo, y0 + 14), (90, 90, 90), 1)
        if self.prob is not None:
            relleno = int(largo * min(1.0, self.prob))
            color_barra = (40, 40, 220) if self.prob >= self.detector.umbral else (80, 170, 60)
            cv2.rectangle(img, (x0, y0), (x0 + relleno, y0 + 14), color_barra, -1)
            texto_p = f"P(caida) = {self.prob:.2f}"
        else:
            texto_p = "P(caida): sin persona"
        xu = x0 + int(largo * min(1.0, self.detector.umbral))
        cv2.line(img, (xu, y0 - 3), (xu, y0 + 17), (255, 255, 255), 2)
        cv2.putText(img, texto_p, (x0, y0 + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1)
        cv2.putText(img, _ascii(self.mensaje)[:70], (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1)
        cv2.putText(img, f"{self._fps:4.1f} fps  -  P: probar  C: estoy bien  Q: salir",
                    (10, alto - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1)

        if self.estado == VERIFICANDO:
            x1, y1, x2, y2 = ancho // 2 - 120, alto - 90, ancho // 2 + 120, alto - 35
            self.boton = (x1, y1, x2, y2)
            cv2.rectangle(img, (x1, y1), (x2, y2), (80, 170, 60), -1)
            cv2.putText(img, "ESTOY BIEN (C)", (x1 + 28, y1 + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            palabra = self.verificador.palabra if self.verificador is not None else None
            if palabra:  # también escrita, por si la persona no oye bien
                texto = f"Diga: {_ascii(palabra).upper()}"
                (tw, th), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 3)
                xt, yt = (ancho - tw) // 2, y1 - 20
                cv2.rectangle(img, (xt - 10, yt - th - 10), (xt + tw + 10, yt + 10), (30, 30, 30), -1)
                cv2.putText(img, texto, (xt, yt), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 220, 255), 3)
        else:
            self.boton = (0, 0, 0, 0)

    # ------------------------------------------------------------ bucle principal
    def _atender_tecla(self, tecla: int, t: float) -> bool:
        """Actúa según la tecla presionada. Devuelve True si hay que salir.

        Se llama en TODAS las vueltas del ciclo, también cuando el frame se salta para no pasar de
        FPS_OBJETIVO. Antes, en las vueltas saltadas solo se revisaba Q: cv2.waitKey sacaba la
        tecla de la cola y C o P se perdían cerca de la mitad de las veces (con la cámara a 30 fps
        y el análisis a 15), y la persona podía cancelar con C sin que el sistema se enterara.
        """
        if tecla in (ord("q"), ord("Q"), 27):  # 27 = Esc
            return True
        if tecla in (ord("c"), ord("C")) and self.estado == VERIFICANDO:
            self.cancelado.set()
        if tecla in (ord("p"), ord("P")) and self.estado == MONITOREO:
            self._iniciar_verificacion(t, 1.0)
        return False

    def ejecutar(self) -> None:
        intervalo = 1.0 / self.cfg.fps_objetivo
        t_ultimo = 0.0
        fallos = 0
        print("Listo. Presione Q en la ventana de video para salir.")
        try:
            while True:
                lectura = self.camara.leer()
                if lectura is None:
                    fallos += 1
                    if fallos > 100:
                        raise RuntimeError("La cámara dejó de enviar imágenes. ¿Se cerró DroidCam o se soltó el cable?")
                    time.sleep(0.05)
                    continue
                fallos = 0
                t, frame = lectura
                if t - t_ultimo < intervalo * 0.9:  # limita el trabajo a FPS_OBJETIVO
                    # Aunque el frame se salte, la tecla se atiende completa (C, P y Q).
                    if self._atender_tecla(cv2.waitKey(1) & 0xFF, t):
                        break
                    continue
                if t_ultimo:
                    self._fps = 0.9 * self._fps + 0.1 / max(t - t_ultimo, 1e-3)
                t_ultimo = t

                esqueleto = self.pose.procesar(frame, t)
                self.buffer.agregar(t, frame)
                if self.grabacion is not None and not self.grabacion.completa:
                    self.grabacion.agregar(t, frame)
                self.ventana.agregar(t, esqueleto)
                self._actualizar(t, frame.shape[1] / frame.shape[0])

                vista = frame.copy()
                dibujar_esqueleto(vista, esqueleto)
                self._dibujar_panel(vista, t)
                cv2.imshow(NOMBRE_VENTANA, vista)

                if self._atender_tecla(cv2.waitKey(1) & 0xFF, t):
                    break
                if cv2.getWindowProperty(NOMBRE_VENTANA, cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            self.camara.cerrar()
            self.pose.cerrar()
            cv2.destroyAllWindows()


def main() -> None:
    import faulthandler

    faulthandler.enable()  # si la cámara o el audio fallan en C (Segmentation fault), muestra en qué línea
    parser = argparse.ArgumentParser(description="Agente de detección de caídas")
    parser.add_argument("--camara", type=int, default=None, help="índice de la cámara (por defecto CAMARA_INDICE del .env)")
    parser.add_argument("--umbral", type=str, default="", help="umbral manual de P(caída), por ejemplo 0.6")
    parser.add_argument("--sin-microfono", action="store_true", help="cancelar solo con el botón o la tecla C")
    parser.add_argument("--sin-telegram", action="store_true", help="no enviar alertas, solo guardar el clip")
    Aplicacion(parser.parse_args()).ejecutar()


if __name__ == "__main__":
    main()
