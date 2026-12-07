# Sistema inteligente de detección de caídas

Un programa en Python vigila con la cámara de un celular, conectado por USB al computador, a una persona mayor
o con movilidad reducida. Si detecta una posible caída, le pregunta en voz alta si está bien y, si no responde,
envía al cuidador un mensaje por Telegram con un clip del momento.

**Para instalar, ejecutar y entrenar, siga [INSTRUCCIONES.md](INSTRUCCIONES.md) (Windows) o
[INSTRUCCIONES_LINUX.md](INSTRUCCIONES_LINUX.md) (Linux).**

Para entrenar con videos ya grabados y organizados en carpetas (`caida/`, `no caida/`), ver
[docs/ENTRENAR_CON_VIDEOS.md](docs/ENTRENAR_CON_VIDEOS.md). Para entrenar un segundo modelo con videos largos
etiquetados por OmniFall (UP-Fall, Multiple Cameras Fall), ver [docs/ENTRENAR_CON_OMNIFALL.md](docs/ENTRENAR_CON_OMNIFALL.md). La explicación completa del código está en
[docs/EXPLICACION_CODIGO.md](docs/EXPLICACION_CODIGO.md).

## Cómo funciona

```
Celular (DroidCam por USB)
   └─> Capa 1 · Monitoreo: MediaPipe Pose (33 puntos) → variables por ventana de 2 s → P(caída)
          └─ si P(caída) ≥ umbral ─> Capa 2 · Verificación: hasta 3 preguntas por el altavoz,
                                         respuesta por micrófono o botón
                                            └─ sin respuesta o «ayuda» ─> Capa 3 · Alerta: clip .mp4 por Telegram
```

Estados del agente: `MONITOREO → CONFIRMANDO → VERIFICANDO → ALERTA → COOLDOWN → MONITOREO`.
En CONFIRMANDO espera 1 s y revisa la postura: si el torso sigue erguido (por ejemplo, la persona se sentó),
descarta la alarma sin preguntar.

## Estructura del repositorio

| Carpeta / archivo | Contenido |
| --- | --- |
| `src/app.py` | Aplicación principal: máquina de estados, hilos e interfaz en una ventana de OpenCV |
| `src/config.py` | Parámetros y rutas; se ajustan en `.env` |
| `src/vision/` | Cámara (`camara.py`), esqueleto con MediaPipe (`pose.py`), buffer y clip .mp4 (`buffer.py`) |
| `src/ml/` | Variables por ventana, línea base, etiquetado de ventanas, métricas y detector en vivo |
| `src/alerts/` | Voz (`voz.py`), micrófono (`escucha.py`), verificación (`verificador.py`) y Telegram (`telegram.py`) |
| `scripts/` | Utilidades: probar Telegram, cámara y voz; grabar videos; extraer esqueletos; entrenar; evaluar |
| `data/etiquetas.csv` | Videos y segundos de cada caída (se sube a Git; los videos no) |
| `data/raw/videos/` | Videos de entrenamiento (no se suben a Git) |
| `data/processed/` | Esqueletos extraídos y tabla de ventanas |
| `models/` | Modelo entrenado `modelo_caidas.joblib` y modelo de pose descargado |
| `reports/` | Resultados del entrenamiento: tablas y gráficas para el informe |
| `tests/` | Pruebas automáticas con esqueletos sintéticos |

## Temas del curso

| Semana | Dónde está en el código |
| --- | --- |
| 1–2 · Agentes y PEAS | `src/app.py`: agente basado en modelo con estados |
| 4 · Datos y atributos | `src/ml/variables.py`, `src/ml/ventanas.py`, partición por persona |
| 5 · Modelos clásicos | `scripts/entrenar.py`: logística, árbol, random forest, gradient boosting |
| 6 · Evaluación | `src/ml/evaluacion.py`, `src/ml/linea_base.py`: F2, umbral por costo, GroupKFold, falsas alarmas/h |
| 8 · Transfer learning | `src/vision/pose.py`: MediaPipe Pose preentrenado como extractor |
