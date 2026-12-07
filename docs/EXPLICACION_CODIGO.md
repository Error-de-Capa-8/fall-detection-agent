# Sistema Inteligente de Detección de Caídas · Explicación del código

Guía para exponer el proyecto. Explica qué hace cada archivo, qué funciones y clases tiene, qué reciben y qué devuelven, cuáles modelos se usan y por qué, y presenta los diagramas de arquitectura de software del sistema.

**Contenido**

1. [Visión general](#1-visión-general)
2. [Estructura del repositorio](#2-estructura-del-repositorio)
3. [Explicación archivo por archivo](#3-explicación-archivo-por-archivo)
   - 3.1 [Configuración: `src/config.py`](#31-srcconfigpy)
   - 3.2 [Aplicación principal: `src/app.py`](#32-srcapppy)
   - 3.3 [Visión: `src/vision/`](#33-visión-srcvision)
   - 3.4 [Aprendizaje automático: `src/ml/`](#34-aprendizaje-automático-srcml)
   - 3.5 [Alertas: `src/alerts/`](#35-alertas-srcalerts)
   - 3.6 [Scripts de entrenamiento y utilidades: `scripts/`](#36-scripts-scripts)
   - 3.7 [Pruebas automáticas: `tests/`](#37-pruebas-automáticas-tests)
4. [Los modelos](#4-los-modelos)
5. [Métricas y cómo se elige el modelo](#5-métricas-y-cómo-se-elige-el-modelo)
6. [Diagramas de arquitectura](#6-diagramas-de-arquitectura)
7. [Preguntas que puede hacer el jurado](#7-preguntas-que-puede-hacer-el-jurado)

---

## 1. Visión general

El sistema vigila con la cámara de un celular (conectado por USB con DroidCam, así que el computador lo ve como una webcam) a una persona mayor o con movilidad reducida. Funciona en tres capas:

| Capa | Qué hace | Dónde está |
| --- | --- | --- |
| **1. Monitoreo** | Cada frame pasa por MediaPipe Pose, que devuelve 33 puntos del cuerpo. Con los últimos 2 segundos de puntos se calculan 9 variables físicas (velocidad de la cadera, inclinación del torso, etc.) y un clasificador entrenado da la probabilidad de caída. | `src/vision/`, `src/ml/` |
| **2. Verificación** | Si la probabilidad supera el umbral, el computador pregunta en voz alta hasta 3 veces «¿Estás bien?» y escucha la respuesta por el micrófono. La persona también puede pulsar el botón «ESTOY BIEN» o la tecla C. | `src/alerts/voz.py`, `escucha.py`, `verificador.py` |
| **3. Alerta** | Si no hay respuesta o la persona pide ayuda, se arma un clip .mp4 con los segundos antes y después de la caída y se envía al cuidador por Telegram. | `src/vision/buffer.py`, `src/alerts/telegram.py` |

El programa es un **agente basado en modelo con estados** (tema de las semanas 1 y 2 del curso):

```
MONITOREO → VERIFICANDO → ALERTA → COOLDOWN → MONITOREO
                └── (la persona responde «estoy bien») ──→ MONITOREO
```

**Descripción PEAS del agente**

| Elemento | En este proyecto |
| --- | --- |
| **P**erformance (medida de desempeño) | Detectar la mayor cantidad de caídas (recall alto, medido con F2) con pocas falsas alarmas por hora |
| **E**nvironment (entorno) | Habitación de la persona, iluminación variable, otras actividades parecidas (sentarse, acostarse) |
| **A**ctuators (actuadores) | Altavoz (preguntas), pantalla (estado y botón), mensaje de Telegram con video |
| **S**ensors (sensores) | Cámara del celular, micrófono, teclado y mouse |

---

## 2. Estructura del repositorio

```
fall-detection-agent/
├── src/                      Código de la aplicación (se importa como paquete)
│   ├── app.py                Agente: máquina de estados, bucle principal e interfaz
│   ├── config.py             Parámetros y rutas (se ajustan en .env)
│   ├── vision/
│   │   ├── camara.py         Lectura de la cámara (OpenCV)
│   │   ├── pose.py           Esqueleto con MediaPipe Pose
│   │   └── buffer.py         Últimos segundos de video y exportación a .mp4
│   ├── ml/
│   │   ├── variables.py      Las 9 variables cinemáticas de una ventana
│   │   ├── ventanas.py       De videos etiquetados a una tabla de ventanas
│   │   ├── carpeta.py        Lo mismo, para videos organizados en carpetas
│   │   ├── linea_base.py     Regla fija (sin aprendizaje) para comparar
│   │   ├── evaluacion.py     Métricas y elección del umbral
│   │   └── detector.py       Detector en tiempo real (ventana + modelo)
│   └── alerts/
│       ├── voz.py            Genera y reproduce los audios de las preguntas
│       ├── escucha.py        Micrófono y reconocimiento de voz
│       ├── verificador.py    Hilo que pregunta y espera la respuesta
│       └── telegram.py       Envío de mensajes y videos por Telegram
├── scripts/                  Programas que se ejecutan desde la terminal
│   ├── extraer_esqueletos.py       Entrenamiento paso 1 (videos grabados)
│   ├── construir_dataset.py        Entrenamiento paso 2
│   ├── entrenar.py                 Entrenamiento paso 3: compara y guarda el modelo
│   ├── evaluar_prueba.py           Entrenamiento paso 4: prueba final
│   ├── generar_reporte_html.py     Gráficas en HTML para justificar el modelo elegido
│   ├── importar_carpeta.py         Paso 1 alternativo: videos por carpetas
│   ├── revisar_caidas.py           Revisión manual del momento de la caída
│   ├── construir_dataset_carpeta.py Paso 2 alternativo con filtros
│   ├── grabar_video.py             Graba videos y marca caídas con el teclado
│   ├── listar_camaras.py, probar_telegram.py, probar_voz.py   Utilidades
│   └── _raiz.py                    Permite importar src/ desde los scripts
├── tests/                    Pruebas automáticas con esqueletos sintéticos
├── data/                     Etiquetas y videos
│   └── processed/            Esqueletos y ventanas.csv (*)
├── models/                   modelo_caidas.joblib y el modelo de MediaPipe (*)
├── reports/                  Tablas y gráficas del entrenamiento (*)
├── requirements.txt          Librerías
├── temp/                     Audios de voz, clips de alertas y registro (*)
└── .env.ejemplo              Plantilla de configuración

(*) Si no existe, se crea automáticamente al entrenar el modelo o al ejecutar la aplicación.
```

> **Importante:** las carpetas marcadas con (\*) (`models/`, `reports/`, `data/processed/` y `temp/`) no vienen con el proyecto. **Si no existen, se crean solas** la primera vez que se ejecuta el script que las usa: `models/` al ejecutar la aplicación o los scripts de extracción (descarga el modelo de MediaPipe) y al entrenar (`entrenar.py` guarda ahí `modelo_caidas.joblib`); `reports/` al entrenar (`entrenar.py`). No hay que crearlas a mano. El detalle está en la tabla de abajo.

**Carpetas que no vienen en el repositorio y se crean solas**

Las carpetas `models/`, `reports/`, `temp/` y `data/processed/` no existen al descargar el proyecto: los programas las crean la primera vez que las necesitan (con `mkdir(parents=True, exist_ok=True)`), así que no hay que crearlas a mano.

| Carpeta | Quién la crea y cuándo | Qué guarda |
| --- | --- | --- |
| `models/` | La primera vez que se usa MediaPipe (`asegurar_modelo_pose` en `src/vision/pose.py`, al ejecutar `src/app.py`, `extraer_esqueletos.py` o `importar_carpeta.py`), porque descarga ahí el modelo de pose. También `entrenar.py` al guardar el modelo. | `pose_landmarker_lite.task` (modelo de MediaPipe descargado) y `modelo_caidas.joblib` (clasificador entrenado) |
| `reports/` | `entrenar.py` (y `evaluar_prueba.py` y `generar_reporte_html.py`) | Tablas y gráficas del entrenamiento y de la prueba final |
| `data/processed/` | `extraer_esqueletos.py`, `importar_carpeta.py` y los scripts que construyen el dataset | Esqueletos `.npz` y la tabla `ventanas.csv` |
| `temp/` | `src/app.py` (audios de voz, clips y registro de alertas) | `voz/`, `clips/`, `alertas.log` |

Sin modelo entrenado en `models/modelo_caidas.joblib`, la aplicación funciona igual usando la regla fija (ver `src/ml/detector.py`).

**Librerías principales** (`requirements.txt`)

| Librería | Para qué se usa |
| --- | --- |
| `mediapipe` | Modelo preentrenado que detecta los 33 puntos del cuerpo. Trae también OpenCV, NumPy y Matplotlib |
| `opencv` (`cv2`) | Leer la cámara y los videos, dibujar la interfaz, comprimir frames en JPEG |
| `numpy`, `pandas` | Cálculo numérico y tablas de datos |
| `scikit-learn` | Modelos de clasificación, validación cruzada y métricas |
| `joblib` | Guardar y cargar el modelo entrenado |
| `requests` | Llamar a la API de Telegram |
| `imageio-ffmpeg` | Trae `ffmpeg` para codificar el clip .mp4 y convertir los audios |
| `edge-tts` | Genera una sola vez los audios de las preguntas con voz neuronal |
| `SpeechRecognition`, `PyAudio` | Micrófono y reconocimiento de voz (servicio gratuito de Google) |
| `pytest` | Pruebas automáticas |

---

## 3. Explicación archivo por archivo

> Convenciones: `np.ndarray (N, 33, 4)` significa un arreglo de NumPy con N frames, 33 puntos y 4 valores por punto (x, y, z, visibilidad). Las funciones cuyo nombre empieza con `_` son internas (de uso privado dentro del archivo).

### 3.1 `src/config.py`

**¿Qué hace?** Reúne en un solo lugar todos los parámetros del sistema (cámara, ventana de análisis, voz, Telegram, costos del entrenamiento) y las rutas de carpetas y archivos. Cada parámetro tiene un valor por defecto y se puede cambiar en el archivo `.env` sin tocar el código. Lee el `.env` sin librerías externas.

**Funciones**

| Función | ¿Qué hace? | Parámetros | Devuelve |
| --- | --- | --- | --- |
| `_cargar_env(ruta)` | Lee el archivo `.env` línea por línea. Ignora líneas vacías y comentarios (`#`), separa `CLAVE=VALOR`, quita comillas y lo guarda como variable de entorno (sin pisar las que ya existan). | `ruta: Path`: ubicación del `.env` | `None` |
| `_float(nombre, defecto)` | Lee una variable de entorno como número decimal; si está vacía usa el valor por defecto. | `nombre: str`, `defecto: float` | `float` |
| `_int(nombre, defecto)` | Igual, pero como entero. | `nombre: str`, `defecto: int` | `int` |
| `_texto(nombre, defecto="")` | Igual, pero como texto sin espacios a los lados. | `nombre: str`, `defecto: str` | `str` |

**Constantes de rutas:** `RAIZ` (carpeta del proyecto), `RUTA_MODELO` (`models/modelo_caidas.joblib`), `RUTA_MODELO_POSE` (`models/pose_landmarker_lite.task`), `DIR_VOZ` y `DIR_CLIPS` (en `temp/`), `RUTA_LOG_ALERTAS`, `DIR_VIDEOS` (`data/raw/videos`), `RUTA_ETIQUETAS` (`data/etiquetas.csv`), `DIR_ESQUELETOS`, `RUTA_VENTANAS` (`data/processed/ventanas.csv`), `DIR_REPORTES` (`reports/`).

**Clase `Config`** (dataclass inmutable, `frozen=True`). Se crea una sola instancia, `CONFIG`, que importan los demás módulos.

| Atributo | Por defecto | Significado |
| --- | --- | --- |
| `camara_indice` | 1 | Índice de la cámara del celular |
| `ancho_proceso` | 640 | Ancho al que se reduce cada frame antes de analizarlo |
| `fps_objetivo` | 15 | Frames por segundo que se analizan |
| `ventana_s` | 2.0 | Duración de la ventana de análisis (s) |
| `post_s` | 0.7 | Tramo final de la ventana donde se mide si la persona quedó quieta (s) |
| `paso_s` | 0.25 | Cada cuánto se evalúa una ventana (s) |
| `buffer_s` | 8 | Segundos de video guardados antes de la detección |
| `post_evento_s` | 4 | Segundos grabados después de la detección |
| `intentos` | 3 | Preguntas de voz antes de alertar |
| `espera_respuesta_s` | 6 | Segundos de espera por cada pregunta |
| `idioma_voz` | `es-CO` | Idioma del reconocimiento de voz |
| `microfono_indice` | vacío | Micrófono (vacío = el predeterminado) |
| `voz_tts` | `es-CO-SalomeNeural` | Voz con la que se generan los audios |
| `cooldown_s` | 60 | Pausa después de una alerta |
| `telegram_token`, `telegram_chat_id` | vacíos | Credenciales del bot |
| `umbral_manual` | vacío | Umbral de P(caída) fijado a mano |
| `costo_falso_negativo` | 10 | Costo de no detectar una caída |
| `costo_falso_positivo` | 1 | Costo de una falsa alarma |
| `semilla` | 42 | Semilla aleatoria para que los resultados se repitan |

---

### 3.2 `src/app.py`

**¿Qué hace?** Es el programa principal (`python -m src.app`). Abre la cámara, carga los modelos y ejecuta un bucle que, frame a frame: obtiene el esqueleto, guarda el video, calcula la probabilidad de caída y actualiza la **máquina de estados** del agente. Dibuja la interfaz en una ventana de OpenCV con el esqueleto, el estado, la barra de probabilidad y el botón «ESTOY BIEN». La verificación por voz y el envío de la alerta corren en **hilos aparte** para que la cámara nunca se detenga.

**Constantes:** `MONITOREO`, `VERIFICANDO`, `ALERTA`, `COOLDOWN` (nombres de los estados), `COLOR_ESTADO` (color de cada estado en pantalla), `NOMBRE_VENTANA`.

**Funciones sueltas**

| Función | ¿Qué hace? | Parámetros | Devuelve |
| --- | --- | --- | --- |
| `_ascii(texto)` | Quita tildes y caracteres especiales, porque OpenCV no los puede dibujar. | `texto: str` | `str` sin tildes |
| `main()` | Lee los argumentos de la terminal (`--camara`, `--umbral`, `--sin-microfono`, `--sin-telegram`), crea la `Aplicacion` y la ejecuta. | — | `None` |

**Clase `Aplicacion`**

| Método | ¿Qué hace? | Parámetros | Devuelve |
| --- | --- | --- | --- |
| `__init__(args)` | Crea todos los componentes: `DetectorCaidas` (modelo), `DetectorPose` (MediaPipe), `Camara`, `BufferVideo`, `VentanaDeslizante`, `Voz` (genera los audios si faltan) y `Escucha` (micrófono; si falla, sigue sin micrófono). Revisa si Telegram está configurado. Inicia el estado en `MONITOREO` y registra el clic del mouse. | `args: argparse.Namespace` | — |
| `_clic(evento, x, y, _flags, _param)` | Se llama cuando hay un clic en la ventana. Si el estado es `VERIFICANDO` y el clic cae dentro del botón, activa la señal `cancelado` («estoy bien»). | Datos del evento de OpenCV | `None` |
| `_iniciar_verificacion(t, prob)` | Pasa a `VERIFICANDO`: congela el buffer de video en una `GrabacionEvento` (que seguirá grabando `post_evento_s` segundos), limpia la señal de cancelación y arranca el hilo `Verificador`. | `t: float` (instante), `prob: float` (probabilidad detectada) | `None` |
| `_tarea_alerta(frames, motivo, prob)` | Corre en un hilo. Reproduce «Estoy avisando a tu cuidador», exporta el clip a `.mp4`, lo envía por Telegram (si falla el video, envía solo el texto) o lo guarda en `temp/clips` si no hay Telegram, y escribe una línea en `temp/alertas.log`. | `frames: list` (frames JPEG con su tiempo), `motivo: str`, `prob: float` | `None` |
| `_volver_a_monitoreo(mensaje)` | Regresa al estado `MONITOREO` y **vacía la ventana de esqueletos**, para que la misma caída no vuelva a dispararse. | `mensaje: str` (texto para la pantalla) | `None` |
| `_actualizar(t, aspecto)` | **Corazón del agente: la máquina de estados.** En `MONITOREO`, cada `paso_s` pide la probabilidad al detector y, si supera el umbral, inicia la verificación. En `VERIFICANDO`, cuando el hilo termina, decide: «bien» → vuelve a monitorear; «ayuda» o «sin respuesta» → `ALERTA`. En `ALERTA`, espera a que el clip esté completo y lanza el hilo de alerta; cuando termina pasa a `COOLDOWN`. En `COOLDOWN`, espera `cooldown_s` y vuelve a monitorear. | `t: float` (tiempo actual), `aspecto: float` (ancho/alto del frame) | `None` |
| `_dibujar_panel(img, t)` | Dibuja sobre la imagen la barra superior con el estado, la barra de P(caída) con la marca del umbral, el mensaje actual, los fps y, en `VERIFICANDO`, el botón verde «ESTOY BIEN (C)». | `img: np.ndarray`, `t: float` | `None` (modifica la imagen) |
| `ejecutar()` | Bucle principal. Lee la cámara (si falla más de 100 veces seguidas, se detiene con un mensaje), limita el trabajo a `fps_objetivo`, procesa el esqueleto, alimenta el buffer, la grabación y la ventana, llama a `_actualizar`, muestra la imagen y atiende las teclas: **Q** salir, **C** «estoy bien», **P** simular una caída para probar voz y Telegram. Al salir libera la cámara y MediaPipe. | — | `None` |

---

### 3.3 Visión: `src/vision/`

#### `src/vision/camara.py`

**¿Qué hace?** Abre la cámara con OpenCV y entrega cada frame reducido de tamaño junto con su marca de tiempo. En Windows usa DirectShow, que abre más rápido las cámaras virtuales como DroidCam.

| Función / método | ¿Qué hace? | Parámetros | Devuelve |
| --- | --- | --- | --- |
| `_backend()` | Elige el sistema de captura: `CAP_DSHOW` en Windows, `CAP_ANY` en otros. | — | `int` (constante de OpenCV) |
| `redimensionar(frame, ancho)` | Reduce la imagen a `ancho` píxeles conservando la proporción (si ya es más pequeña, no la toca). Reducir acelera MediaPipe. | `frame: np.ndarray`, `ancho: int` | `np.ndarray` |
| `Camara.__init__(indice, ancho_proceso=640)` | Abre la cámara por su índice y pide 640×480. Si no abre, lanza un error que explica cómo revisar DroidCam. | `indice: int`, `ancho_proceso: int` | — |
| `Camara.leer()` | Lee un frame. | — | `(tiempo: float, frame: np.ndarray)` o `None` si falló |
| `Camara.cerrar()` | Libera la cámara. | — | `None` |
| `listar_camaras(max_indice=6)` | Prueba los índices 0 a 6 y anota los que abren. | `max_indice: int` | `list[(índice, ancho, alto)]` |

#### `src/vision/pose.py`

**¿Qué hace?** Usa **MediaPipe Pose Landmarker (versión lite)**, una red neuronal preentrenada, para convertir cada imagen en un esqueleto de **33 puntos**. Cada punto tiene `x`, `y` (normalizados de 0 a 1 respecto al ancho y alto de la imagen), `z` (profundidad relativa) y `visibilidad` (de 0 a 1). Es la parte de **transfer learning** del proyecto (semana 8): el modelo no se reentrena, se usa como extractor de características.

**Constantes:** `URL_MODELO_POSE` (de dónde se descarga), `N_PUNTOS = 33`, índices de los puntos que usa el proyecto (`NARIZ = 0`, `HOMBRO_IZQ = 11`, `HOMBRO_DER = 12`, `CADERA_IZQ = 23`, `CADERA_DER = 24`) y `CONEXIONES` (pares de puntos para dibujar los huesos).

| Función / método | ¿Qué hace? | Parámetros | Devuelve |
| --- | --- | --- | --- |
| `esqueleto_vacio()` | Crea un esqueleto lleno de `NaN`, que significa «no hay persona en este frame». | — | `np.ndarray (33, 4)` |
| `asegurar_modelo_pose(ruta)` | Si el archivo del modelo no existe, lo descarga (unos 5 MB) a un archivo temporal y luego lo renombra, para no dejar un archivo a medias. | `ruta: Path` | `Path` del modelo |
| `DetectorPose.__init__(ruta_modelo)` | Configura MediaPipe en modo **VIDEO** (aprovecha el frame anterior para seguir a la persona), con una sola persona y confianza mínima de 0,5. | `ruta_modelo: Path` | — |
| `DetectorPose.procesar(frame_bgr, t_s)` | Convierte la imagen de BGR a RGB, la pasa a MediaPipe con su marca de tiempo en milisegundos (que debe ser estrictamente creciente) y arma el arreglo de puntos. | `frame_bgr: np.ndarray`, `t_s: float` (segundos) | `np.ndarray (33, 4)`; `NaN` si no hay persona |
| `DetectorPose.cerrar()` | Libera el modelo. | — | `None` |
| `dibujar_esqueleto(frame, esqueleto, color)` | Dibuja los huesos y articulaciones visibles (visibilidad > 0,5) sobre la imagen. | `frame`, `esqueleto (33, 4)`, `color` BGR | `None` (modifica el frame) |

#### `src/vision/buffer.py`

**¿Qué hace?** Guarda los últimos segundos de video en memoria, comprimidos en JPEG para ocupar pocos MB. Cuando hay una posible caída, congela una copia y sigue grabando unos segundos más; así el clip que llega al cuidador muestra la caída completa aunque la verificación por voz tarde. Finalmente codifica el clip en H.264 (.mp4) para que se vea en cualquier celular.

**Tipo:** `Frame = tuple[float, bytes]`: (marca de tiempo, imagen JPEG).

| Función / método | ¿Qué hace? | Parámetros | Devuelve |
| --- | --- | --- | --- |
| `_a_jpeg(frame, calidad)` | Comprime una imagen a JPEG. | `frame: np.ndarray`, `calidad: int` (0–100) | `bytes` |
| `BufferVideo.__init__(segundos, calidad_jpeg=70)` | Crea un buffer circular (`deque`). | `segundos: float`, `calidad_jpeg: int` | — |
| `BufferVideo.agregar(t, frame)` | Añade el frame comprimido y borra los que tengan más de `segundos` de antigüedad. | `t: float`, `frame: np.ndarray` | `None` |
| `BufferVideo.congelar()` | Copia lo que hay en el buffer en este instante. | — | `list[Frame]` |
| `GrabacionEvento.__init__(previos, hasta_t, calidad_jpeg=70)` | Clip de un evento: parte de los frames congelados y graba hasta `hasta_t`. | `previos: list[Frame]`, `hasta_t: float` | — |
| `GrabacionEvento.completa` (propiedad) | Indica si ya se grabó hasta `hasta_t`. | — | `bool` |
| `GrabacionEvento.agregar(t, frame)` | Añade frames mientras `t ≤ hasta_t`. | `t: float`, `frame: np.ndarray` | `None` |
| `exportar_mp4(frames, ruta)` | Descomprime los JPEG, calcula los fps reales (entre 5 y 30) y envía las imágenes a `ffmpeg`, que las codifica en H.264. | `frames: list[Frame]`, `ruta: Path` | `Path` del .mp4 (error si hay menos de 2 frames o falla ffmpeg) |

---

### 3.4 Aprendizaje automático: `src/ml/`

#### `src/ml/variables.py`

**¿Qué hace?** Es la **ingeniería de atributos** (semana 4). Los 33 puntos crudos no dicen «caída»; estas 9 variables físicas sí. Recibe los esqueletos de una ventana de 2 segundos y devuelve 9 números. Dos decisiones importantes:

- **Todas las distancias se dividen por la longitud hombro–cadera** (el torso) de la persona, para que los valores no dependan de qué tan lejos esté de la cámara.
- **Las velocidades usan la marca de tiempo real** de cada frame, no el número de frame, porque la cámara no siempre entrega los mismos fps.

**Las 9 variables (`NOMBRES_VARIABLES`)**

| # | Variable | Qué mide | Por qué ayuda a detectar caídas |
| --- | --- | --- | --- |
| 1 | `vel_max_cadera` | Mayor velocidad de bajada de la cadera (torsos por segundo) | En una caída la cadera baja mucho más rápido que al sentarse |
| 2 | `descenso_cadera` | Cuánto bajó la cadera entre el inicio y el final de la ventana | La persona termina más abajo |
| 3 | `vel_max_cabeza` | Mayor velocidad de bajada de la cabeza (nariz) | La cabeza es lo que más baja en una caída |
| 4 | `angulo_torso_inicio` | Inclinación del torso al inicio (0° = de pie, 90° = acostado) | Contexto: de dónde partió la persona |
| 5 | `angulo_torso_final` | Inclinación del torso al final | Después de caer, el torso queda casi horizontal |
| 6 | `vel_max_angulo` | Mayor velocidad de cambio de la inclinación (°/s) | Caer es un giro brusco; acostarse es lento |
| 7 | `aspecto_final` | Ancho/alto del cuerpo al final (de pie < 1, acostado > 1) | El cuerpo queda «ancho» en el suelo |
| 8 | `cambio_aspecto` | Cuánto cambió ancho/alto entre el inicio y el final | Paso de vertical a horizontal |
| 9 | `movimiento_final` | Movimiento medio de los puntos en los últimos 0,7 s | Tras una caída grave la persona queda quieta |

**Constantes:** `MIN_FRAMES = 6` (frames con persona necesarios) y `MIN_COBERTURA = 0.6` (al menos 60 % de los frames con persona).

| Función | ¿Qué hace? | Parámetros | Devuelve |
| --- | --- | --- | --- |
| `_suavizar(x, k=3)` | Promedio móvil de 3 valores, para que el temblor de MediaPipe no parezca un movimiento real. | `x: np.ndarray`, `k: int` | `np.ndarray` suavizado |
| `_media_segura(x)` | Promedio que ignora `NaN`; si no hay valores, devuelve 0. | `x: np.ndarray` | `float` |
| `variables_ventana(t, esqueletos, aspecto, ventana_s, post_s)` | Calcula las 9 variables. Pasos: (1) descarta la ventana si hay pocos frames con persona o cubre menos de la mitad de la ventana; (2) multiplica `x` por el aspecto de la imagen para que `x` e `y` estén en las mismas unidades; (3) divide todo por la mediana de la longitud del torso; (4) calcula velocidades de cadera y cabeza (en la imagen `y` crece hacia abajo, así que positivo = bajando); (5) calcula el ángulo del torso con `arctan2`; (6) calcula ancho/alto del cuerpo con los puntos visibles; (7) mide el movimiento medio en los últimos `post_s` segundos. Compara el primer cuarto con el último cuarto de la ventana. | `t: (N,)` tiempos en s; `esqueletos: (N, 33, 4)`; `aspecto: float` (ancho/alto de la imagen); `ventana_s: float`; `post_s: float` | `np.ndarray` de 9 valores, o `None` si no hay datos suficientes |

#### `src/ml/ventanas.py`

**¿Qué hace?** Convierte cada video etiquetado en muchas filas de una tabla. Recorre el video con **ventanas deslizantes** de 2 s que avanzan de a 0,25 s; cada ventana se convierte en 9 variables y recibe una etiqueta:

- **1 (caída):** la caída terminó dentro de la ventana, con al menos 0,25 s de margen a cada lado.
- **0 (normal):** la ventana está lejos de cualquier caída.
- **Zona gris (`GRIS = -1`):** la ventana toca una caída pero no la contiene completa. **Se descarta** para no confundir al modelo con etiquetas dudosas.

**Constantes:** `GRIS = -1`, `COLUMNAS_ETIQUETAS = ["video", "persona", "caida_inicio_s", "caida_fin_s", "split"]`.

| Función | ¿Qué hace? | Parámetros | Devuelve |
| --- | --- | --- | --- |
| `leer_etiquetas(ruta)` | Lee `data/etiquetas.csv`, revisa que tenga las columnas necesarias y normaliza la columna `split` (vacío = «entrenamiento»). Un video sin caídas lleva vacías las columnas de caída. | `ruta: Path` | `pd.DataFrame` |
| `caidas_de(df_video)` | Extrae los intervalos de caída de las filas de un video. | `df_video: pd.DataFrame` | `list[(inicio_s, fin_s)]` |
| `etiquetar(t_fin, ventana_s, caidas)` | Decide la etiqueta de la ventana que termina en `t_fin`, con las reglas de arriba. | `t_fin: float`, `ventana_s: float`, `caidas: list[(float, float)]` | `1`, `0` o `GRIS (-1)` |
| `ventanas_de_video(t, esqueletos, aspecto, caidas, ventana_s, post_s, paso_s)` | Recorre el video con ventanas deslizantes, etiqueta cada una, salta las grises, calcula sus variables y arma las filas. | `t`, `esqueletos`, `aspecto`, `caidas`, `ventana_s`, `post_s`, `paso_s` | `list[dict]`, cada dict con `t_fin`, `etiqueta` y las 9 variables |

#### `src/ml/carpeta.py`

**¿Qué hace?** Permite entrenar con videos ya grabados que están organizados en carpetas (`data-video/caida/` y `data-video/no caida/`), sin escribir un CSV de etiquetas a mano. La etiqueta de cada video sale del nombre de su carpeta. Resuelve tres problemas:

1. **Clips cortos:** un video más corto que la ventana (la mayoría dura ~1,9 s) se convierte en **una sola ventana** con la etiqueta de su carpeta.
2. **Momento de la caída:** en los videos largos de caída se busca automáticamente cuándo baja más la cabeza; luego se puede revisar a mano con `scripts/revisar_caidas.py`.
3. **Escenas en lugar de personas:** los nombres de archivo no dicen quién aparece, así que los videos se agrupan por **escena** (mismo fondo y misma cámara). La escena hace las veces de «persona» en la validación cruzada, para no evaluar con videos casi iguales a los de entrenamiento.

**Constantes:** `EXTENSIONES_VIDEO` (.mp4, .avi, .mov, .mkv, …) y `COLUMNAS_LISTA` (columnas de `data/videos_carpeta.csv`: video, clase, etiqueta, escena, duración, tamaño, fps, % de detección, corto, inicio y fin de la caída, revisado, usar, split).

| Función | ¿Qué hace? | Parámetros | Devuelve |
| --- | --- | --- | --- |
| `normalizar(texto)` | Pasa a minúsculas, quita tildes, guiones y espacios repetidos (`"No Caída"` → `"no caida"`). | `texto: str` | `str` |
| `es_clase_caida(nombre_carpeta)` | Decide si una carpeta es de caídas: `caida`, `Caídas`, `fall` → sí; `no caida`, `sin caida`, `adl`, `normal` → no. | `nombre_carpeta: str` | `bool` |
| `listar_videos(carpeta)` | Recorre las subcarpetas y lista los archivos de video. | `carpeta: Path` | `list[(ruta_relativa, clase, etiqueta)]` |
| `nombre_esqueleto(video_relativo)` | Nombre del archivo `.npz` del esqueleto: conserva carpeta y extensión, porque `1 (5).avi` y `1 (5).mp4` son videos distintos. | `video_relativo: str` | `str` (ej. `caida__1 (5).mp4.npz`) |
| `altura_cabeza(esqueletos)` | Altura de la cabeza en cada frame: la nariz si es visible; si no, el punto medio de los hombros. | `esqueletos: (N, 33, 4)` | `np.ndarray (N,)` |
| `_mediana_movil(x, k=5)` | Filtro de mediana que quita saltos sueltos de MediaPipe. | `x: np.ndarray`, `k: int` | `np.ndarray` |
| `buscar_caida(t, esqueletos, horizonte_s=1.0, minimo=0.08)` | Busca el tramo de 1 s en que la cabeza baja más. El inicio es cuando ya bajó el 10 % y el fin cuando llega al 90 % (se alarga si sigue bajando, para caídas lentas). Si el descenso es menor a `minimo`, no hay caída clara. | `t`, `esqueletos`, `horizonte_s: float`, `minimo: float` (fracción del alto de la imagen) | `(inicio_s, fin_s, descenso)` o `None` |
| `firma_escena(frames_grises)` | Promedia varios frames reducidos a 32×18 píxeles: el fondo queda y la persona, que se mueve, se difumina. Normaliza el resultado (media 0, desviación 1). | `frames_grises: list[np.ndarray]` | `np.ndarray` (576 valores) |
| `agrupar_escenas(firmas, resoluciones, parecido=0.85)` | **Componentes conexas**: dos videos de la misma resolución con correlación de fondo ≥ 0,85 quedan en la misma escena, y la relación es transitiva (si A se parece a B y B a C, los tres son una escena). Así una misma grabación no queda partida en varias «escenas» que podrían caer en entrenamiento y en prueba. | `firmas: np.ndarray`, `resoluciones: list[str]`, `parecido: float` | `np.ndarray` con el número de grupo de cada video |
| `elegir_prueba(lista, fraccion, semilla)` | Reserva **escenas completas** para la prueba final hasta cubrir ~`fraccion` de los videos de cada clase, empezando por escenas con videos largos para que la prueba también mida la detección en video continuo. Una escena nunca queda partida entre entrenamiento y prueba. | `lista: pd.DataFrame`, `fraccion: float`, `semilla: int` | `pd.Series` con «entrenamiento» o «prueba» |
| `ventanas_de_fila(fila, datos, ventana_s, post_s, paso_s)` | Genera las ventanas de un video de la lista: clip corto → una ventana; video largo sin caída → ventanas todas 0; video largo con caída → ventanas etiquetadas con su momento (si no tiene momento conocido, no aporta ventanas). | `fila: pd.Series`, `datos` (contenido del `.npz`), `ventana_s`, `post_s`, `paso_s` | `list[dict]` |

#### `src/ml/linea_base.py`

**¿Qué hace?** Define una **regla fija, sin aprendizaje**, que sirve de punto de comparación. Responde la pregunta «¿por qué hace falta IA y no un simple `if`?»: si el modelo entrenado no le gana a esta regla, eso se reporta como hallazgo.

| Función / método | ¿Qué hace? | Parámetros | Devuelve |
| --- | --- | --- | --- |
| `_matriz(X)` | Convierte una tabla de pandas (o un arreglo) en matriz NumPy con las columnas en el orden correcto. | `X` | `np.ndarray` |
| `LineaBaseHeuristica.__init__(vel_cadera=2.5, angulo_final=50.0, movimiento=0.5)` | Guarda los umbrales de la regla. | tres `float` | — |
| `fit(X=None, y=None)` | No aprende nada; solo declara las clases [0, 1] para comportarse como un modelo de scikit-learn. | — | `self` |
| `predict_proba(X)` | Cuenta cuántas de tres condiciones se cumplen: (1) la cadera bajó rápido (> 2,5 torsos/s), (2) el torso terminó inclinado (> 50°), (3) la persona quedó quieta (movimiento < 0,5). Devuelve ese conteo dividido por 3 como «probabilidad». | `X` (tabla con las 9 variables) | `np.ndarray (N, 2)`: [P(no caída), P(caída)] |
| `predict(X)` | Caída solo si se cumplen las tres condiciones (P ≥ 0,99). | `X` | `np.ndarray` de 0 y 1 |

#### `src/ml/evaluacion.py`

**¿Qué hace?** Calcula las métricas (semana 6) y elige el umbral de decisión. Como las caídas son raras, la **exactitud engaña** (un modelo que siempre dice «no caída» tendría 95 % de exactitud). Por eso se usan recall, precisión, F2, precisión promedio y falsas alarmas por hora (ver sección 5).

| Función | ¿Qué hace? | Parámetros | Devuelve |
| --- | --- | --- | --- |
| `metricas(y, p, umbral)` | Convierte probabilidades en predicciones con el umbral y calcula recall, precisión, F2, precisión promedio (AP) y la matriz de confusión. | `y: np.ndarray` (etiquetas reales 0/1), `p: np.ndarray` (probabilidades), `umbral: float` | `dict` con `recall`, `precision`, `f2`, `ap`, `vp`, `fp`, `fn`, `vn` |
| `umbral_por_costo(y, p, costo_fn, costo_fp)` | Prueba como umbral cada probabilidad distinta (y 0,5) y se queda con el que **minimiza el costo total** `costo_fn × FN + costo_fp × FP`. En empate elige el umbral más bajo (más recall). | `y`, `p`, `costo_fn: float` (10), `costo_fp: float` (1) | `float` (umbral) |
| `falsas_alarmas_por_hora(df, p, umbral, ventana_s, refractario_s=30.0)` | En los videos **sin caídas**, cuenta cuántas alarmas habría y las divide por las horas de video. Varias ventanas seguidas por encima del umbral cuentan como una sola alarma si están a menos de 30 s (igual que en vivo, donde tras una alarma hay verificación y cooldown). | `df: pd.DataFrame` (ventanas con `video`, `t_fin`, `etiqueta`), `p`, `umbral`, `ventana_s`, `refractario_s` | `float` (alarmas por hora) |

#### `src/ml/detector.py`

**¿Qué hace?** Une la ventana deslizante con el modelo entrenado para dar la probabilidad de caída **en tiempo real**. Si todavía no existe `models/modelo_caidas.joblib`, usa la regla fija; así se puede probar todo el sistema (cámara → voz → Telegram) antes de entrenar.

| Clase / método | ¿Qué hace? | Parámetros | Devuelve |
| --- | --- | --- | --- |
| `VentanaDeslizante.__init__(ventana_s)` | Crea una cola con los esqueletos de los últimos `ventana_s` segundos. | `ventana_s: float` | — |
| `VentanaDeslizante.agregar(t, esqueleto)` | Añade un esqueleto y borra los más viejos que la ventana. | `t: float`, `esqueleto: (33, 4)` | `None` |
| `VentanaDeslizante.limpiar()` | Vacía la ventana. | — | `None` |
| `VentanaDeslizante.arreglos()` | Entrega los datos en el formato que espera `variables_ventana`. | — | `(t: (N,), esqueletos: (N, 33, 4))` |
| `DetectorCaidas.__init__(ruta_modelo, ventana_s, post_s, umbral_manual="")` | Carga el paquete `.joblib` (modelo, umbral, nombre, ventana, variables). Verifica que las variables con las que se entrenó coincidan con las actuales. Si no hay modelo, usa `LineaBaseHeuristica` con umbral 0,99. Si se pasa un umbral manual, lo usa. | `ruta_modelo: Path`, `ventana_s: float`, `post_s: float`, `umbral_manual: str` | — |
| `DetectorCaidas.probabilidad(t, esqueletos, aspecto)` | Calcula las 9 variables de la ventana y le pide al modelo la probabilidad de caída. | `t`, `esqueletos`, `aspecto` | `float` entre 0 y 1, o `None` si no hay persona suficiente |

---

### 3.5 Alertas: `src/alerts/`

#### `src/alerts/voz.py`

**¿Qué hace?** Maneja las frases habladas. Los audios se generan **una sola vez** con `edge-tts` (voz neuronal de Microsoft, necesita internet) y se guardan como `.wav`. Durante la ejecución solo se reproducen, así no se gasta red ni CPU y funciona sin internet.

**Constante `FRASES`:** `pregunta_1`, `pregunta_2`, `pregunta_3` (las tres preguntas, cada vez más insistentes), `cancelado` («Me alegra que estés bien») y `alerta` («Estoy avisando a tu cuidador»).

| Función / método | ¿Qué hace? | Parámetros | Devuelve |
| --- | --- | --- | --- |
| `ruta_audio(directorio, clave)` | Ruta del `.wav` de una frase. | `directorio: Path`, `clave: str` | `Path` |
| `audios_faltantes(directorio)` | Lista las frases cuyo audio no existe. | `directorio: Path` | `list[str]` |
| `generar_audios(directorio, voz, forzar=False)` | Genera cada frase con edge-tts en .mp3, la convierte a .wav mono de 22 050 Hz con ffmpeg y borra el .mp3. | `directorio: Path`, `voz: str`, `forzar: bool` | `None` |
| `Voz.__init__(directorio)` | Guarda dónde están los audios. | `directorio: Path` | — |
| `Voz.decir(clave)` | Reproduce la frase y espera a que termine (`winsound` en Windows, `aplay`/`afplay` en otros). Si falta el audio, imprime el texto. | `clave: str` | `None` |

#### `src/alerts/escucha.py`

**¿Qué hace?** Escucha la respuesta de la persona por el micrófono **solo durante la verificación**. Usa el reconocimiento de voz gratuito de Google a través de `SpeechRecognition` (necesita internet; si falla, la persona puede usar el botón o la tecla C).

**Constantes:** `FRASES_AYUDA` («ayuda», «auxilio», «socorro», «no estoy bien», «me caí», «me duele») y `FRASES_BIEN` («estoy bien», «todo bien», «bien», «sí», «tranquilo», «no pasó nada», «cancelar»).

| Función / método | ¿Qué hace? | Parámetros | Devuelve |
| --- | --- | --- | --- |
| `normalizar(texto)` | Minúsculas, sin tildes y sin signos de puntuación. | `texto: str` | `str` |
| `interpretar(texto)` | Busca frases de ayuda **primero** (porque «no estoy bien» contiene «bien») y luego frases de bienestar. | `texto: str` | `"ayuda"`, `"bien"` o `None` |
| `Escucha.__init__(idioma, indice_microfono=None)` | Abre el micrófono y mide el ruido del cuarto durante 1 s para ajustar la sensibilidad. | `idioma: str`, `indice_microfono: int \| None` | — |
| `Escucha.escuchar(max_espera_s)` | Espera a que alguien hable (máximo 4 s de frase) y lo transcribe con Google. | `max_espera_s: float` | `str` (lo que se dijo), `""` (no se entendió o no hay servicio) o `None` (silencio) |

#### `src/alerts/verificador.py`

**¿Qué hace?** Es la **Capa 2**. Un hilo (`threading.Thread`) que pregunta hasta N veces si la persona está bien y espera la respuesta, sin detener la cámara. Termina con uno de tres resultados: `"bien"`, `"ayuda"` o `"sin_respuesta"`.

| Método | ¿Qué hace? | Parámetros | Devuelve |
| --- | --- | --- | --- |
| `__init__(voz, escucha, intentos, espera_s, cancelado)` | Guarda los componentes. `cancelado` es un `threading.Event` que se activa con el botón o la tecla C. | `voz: Voz`, `escucha: Escucha \| None`, `intentos: int`, `espera_s: float`, `cancelado: threading.Event` | — |
| `run()` | Lo ejecuta el hilo. Llama a `_verificar`; ante cualquier error responde `"sin_respuesta"` (es más seguro avisar al cuidador). | — | `None` (guarda `self.resultado`) |
| `_verificar()` | Para cada intento: reproduce la pregunta, escucha en tramos cortos (máximo 2 s) para revisar seguido si se pulsó el botón, e interpreta lo que oye. Si no hay micrófono, solo espera el botón. | — | `"bien"`, `"ayuda"` o `"sin_respuesta"` |

#### `src/alerts/telegram.py`

**¿Qué hace?** Envía la alerta con la API HTTP de bots de Telegram, usando solo `requests` (sin librerías de bots).

| Función | ¿Qué hace? | Parámetros | Devuelve |
| --- | --- | --- | --- |
| `_revisar(respuesta)` | Verifica que Telegram respondió `ok`; si no, lanza un error con el detalle. | `respuesta: requests.Response` | `dict` (JSON de la respuesta) |
| `enviar_mensaje(token, chat_id, texto, timeout=15)` | Envía un mensaje de texto (`sendMessage`). | `token: str`, `chat_id: str`, `texto: str`, `timeout: float` | `None` |
| `enviar_video(token, chat_id, ruta, texto, timeout=120)` | Envía el clip `.mp4` con el texto como pie (`sendVideo`). | `token`, `chat_id`, `ruta: Path`, `texto`, `timeout` | `None` |
| `chats_recientes(token)` | Lee los mensajes recientes que recibió el bot (`getUpdates`) para encontrar el `TELEGRAM_CHAT_ID` del cuidador. | `token: str` | `list[(chat_id, nombre)]` |

---

### 3.6 Scripts: `scripts/`

Todos se ejecutan desde la raíz del repositorio con `python scripts/<nombre>.py`.

#### `scripts/_raiz.py`

**¿Qué hace?** Agrega la carpeta raíz del proyecto a `sys.path` para que los scripts puedan hacer `from src... import ...`. Cada script lo importa al inicio (`import _raiz`). No tiene funciones.

#### Flujo de entrenamiento A: videos grabados con etiquetas (`data/etiquetas.csv`)

#### `scripts/extraer_esqueletos.py` · Paso 1

**¿Qué hace?** Pasa cada video listado en `data/etiquetas.csv` por MediaPipe y guarda los esqueletos en `data/processed/esqueletos/<video>.npz`. Es el paso más lento, por eso se hace una sola vez por video (con `--forzar` se repite).

| Función | ¿Qué hace? | Parámetros | Devuelve |
| --- | --- | --- | --- |
| `extraer(ruta_video, ruta_salida)` | Lee el video, toma un frame de cada `fps/15` (para analizar a ~15 fps, igual que en vivo), lo reduce a 640 px y obtiene su esqueleto. Crea un `DetectorPose` nuevo por video porque el modo VIDEO exige tiempos crecientes. Guarda tiempos, esqueletos, tamaño y fps en un `.npz` comprimido e informa el % de frames con persona. | `ruta_video: Path`, `ruta_salida: Path` | `None` |
| `main()` | Recorre los videos del CSV, omite los que no existen o ya fueron procesados. | — | `None` |

#### `scripts/construir_dataset.py` · Paso 2

**¿Qué hace?** Convierte los esqueletos en la **tabla de ventanas** `data/processed/ventanas.csv`: una fila por ventana con sus 9 variables, la etiqueta, el video, la persona y el split. Muestra cuántas ventanas hay de cada clase.

| Función | ¿Qué hace? | Parámetros | Devuelve |
| --- | --- | --- | --- |
| `main()` | Para cada video del CSV carga su `.npz`, llama a `ventanas_de_video` con sus caídas y agrega video, persona y split a cada fila. Guarda la tabla y un resumen. | — | `None` |

#### `scripts/entrenar.py` · Paso 3

**¿Qué hace?** Es el script central del aprendizaje automático (semanas 5 y 6). **Compara seis modelos**, elige el mejor y lo guarda.

1. Lee `ventanas.csv` y usa solo las filas de **entrenamiento** (las de prueba se reservan para el paso 4).
2. Hace **validación cruzada por persona (`GroupKFold`)** con hasta 5 pliegues: una persona nunca está a la vez en entrenamiento y en validación. Así se mide qué tan bien funciona con **personas nuevas**.
3. Para cada modelo calcula las probabilidades «fuera de pliegue», elige su umbral por costo y calcula recall, precisión, F2 y AP (media ± desviación entre pliegues) y falsas alarmas por hora.
4. Elige el modelo con **mayor F2** medio (desempate: AP). La regla fija también compite.
5. Reentrena el elegido con todos los datos de entrenamiento y lo guarda en `models/modelo_caidas.joblib` junto con su umbral, nombre, variables, ventana y resultados de validación.
6. Genera en `reports/`: `validacion_modelos.csv`, `modelo_elegido.json`, `importancia_variables.csv`, `curvas_pr.png` y, con `--curva-aprendizaje`, `curva_aprendizaje.png`.

**Constante:** `LINEAS_BASE = {"Clase mayoritaria", "Regla fija"}`.

| Función | ¿Qué hace? | Parámetros | Devuelve |
| --- | --- | --- | --- |
| `candidatos(semilla)` | Crea los seis modelos que compiten (ver sección 4). Los entrenables van en un `Pipeline` con `StandardScaler`. | `semilla: int` | `dict[nombre → modelo]` |
| `validar(modelo, X, y, grupos, cv)` | Para cada pliegue copia el modelo (`clone`), lo entrena con las demás personas y predice las probabilidades de las personas que quedaron fuera. Si un pliegue no tiene caídas en entrenamiento, predice la proporción de caídas. | `modelo`, `X: pd.DataFrame`, `y: np.ndarray`, `grupos: np.ndarray` (persona de cada fila), `cv: GroupKFold` | `(oof: np.ndarray, pliegues: list)`: probabilidades fuera de pliegue e índices de validación de cada pliegue |
| `importancias(modelo)` | Obtiene la importancia de cada variable: `feature_importances_` en árboles, valor absoluto de los coeficientes en la regresión logística. | `modelo` (entrenado) | `pd.Series` ordenada, o `None` si el modelo no la tiene |
| `main()` | Ejecuta los pasos 1 a 6 descritos arriba. | — (argumento `--curva-aprendizaje`) | `None` |

#### `scripts/evaluar_prueba.py` · Paso 4

**¿Qué hace?** Evaluación final con los videos marcados como **prueba** (personas que el modelo nunca vio). Compara el modelo guardado contra la regla fija y guarda los resultados en `reports/prueba_final.json`. Debe usarse **una sola vez, al final**: si después se cambia el modelo por estos números, la prueba deja de ser imparcial.

| Función | ¿Qué hace? | Parámetros | Devuelve |
| --- | --- | --- | --- |
| `main()` | Carga el modelo y las ventanas de prueba, calcula métricas y falsas alarmas/h del modelo y de la regla fija, imprime la tabla y la guarda. | — | `None` |

#### `scripts/generar_reporte_html.py` · Reporte gráfico (después del paso 3 o 4)

**¿Qué hace?** Lee los resultados que dejan `entrenar.py` y `evaluar_prueba.py` en `reports/` y crea **`reports/reporte_modelos.html`**, una página con gráficas de barras que explica **por qué se eligió el modelo**. Sirve para tomar capturas para la presentación. La página no necesita internet ni librerías extra: los datos y las imágenes quedan dentro del archivo. No modifica ningún otro archivo; si falta alguno de los archivos de entrada (por ejemplo, todavía no se corrió `evaluar_prueba.py`), esa parte simplemente no aparece.

Uso:

```
python scripts/entrenar.py --curva-aprendizaje
python scripts/evaluar_prueba.py          (opcional, una sola vez)
python scripts/generar_reporte_html.py --abrir
```

**Qué muestra la página**

| Parte | De dónde salen los datos | Qué explica |
| --- | --- | --- |
| Resumen: modelo elegido, F2, recall, precisión, umbral, falsas alarmas/h | `modelo_elegido.json`, `validacion_modelos.csv` | Cuál modelo ganó y sus números clave |
| «¿Por qué este modelo y no los otros?» | `validacion_modelos.csv` | Texto generado automáticamente: F2 del ganador, cuánto le saca al segundo (y si la diferencia es menor que la variación entre pliegues), cuánto mejora a la regla fija y por qué no sirve la clase mayoritaria |
| 1. F2 por modelo | `validacion_modelos.csv` | Barras con la media y una línea con ± la desviación; el elegido en azul |
| 2. Recall y precisión | `validacion_modelos.csv` | Dos barras por modelo para ver el equilibrio entre no perder caídas y no dar falsas alarmas |
| 3. Precisión promedio (AP) | `validacion_modelos.csv` | Calidad con todos los umbrales; criterio de desempate |
| 4. Falsas alarmas por hora | `validacion_modelos.csv` | Cuánto molestaría cada modelo en el día a día |
| 5. Importancia de las variables | `importancia_variables.csv` | En qué se fija el modelo elegido, con el nombre de cada variable explicado |
| 6. Prueba final | `prueba_final.json` | Modelo elegido frente a la regla fija con personas nuevas, matriz de confusión (barra dividida y tabla) y falsas alarmas/h |
| 7. Datos de entrenamiento | `data/processed/ventanas.csv` | Barra dividida con cuántas ventanas son caída y cuántas normales, en entrenamiento y en prueba |
| 8 y 9. Curvas | `curvas_pr.png`, `curva_aprendizaje.png` | Se insertan las gráficas que ya produce `entrenar.py` |
| Tabla completa | `validacion_modelos.csv` | Todos los números, ordenados por F2 |

Para las proporciones (clases y matriz de confusión) se usó una **barra dividida** en lugar de un gráfico de torta: con una clase tan pequeña (pocas caídas) la porción de la torta casi no se ve, y en la barra se lee mejor junto al número y el porcentaje.

| Función | ¿Qué hace? | Parámetros | Devuelve |
| --- | --- | --- | --- |
| `esc(x)` | Escapa texto para insertarlo en HTML sin romper la página. | `x` | `str` |
| `num(x, dec=2)` | Formatea un número con coma decimal; «—» si falta. | `x`, `dec: int` | `str` |
| `valido(x)` | Indica si `x` es un número que no es `NaN`. | `x` | `bool` |
| `leer_json(ruta)` | Lee un JSON si existe. | `ruta: Path` | `dict` o `None` |
| `imagen_base64(ruta)` | Convierte un PNG en texto para incrustarlo en la página. | `ruta: Path` | `str` (data URI) o `None` |
| `barras(filas, maximo=None, dec=2, unidad="")` | Dibuja barras horizontales en HTML. Cada fila puede tener desviación (línea ±), resaltado y una nota bajo el nombre. | `filas: list[dict]` con `etiqueta`, `valor`, `desv`, `resaltar`, `nota`; `maximo: float` (escala) | `str` (HTML) |
| `barras_agrupadas(grupos, series, maximo=1.0)` | Varias barras por grupo, con leyenda (p. ej. recall y precisión de cada modelo). | `grupos: list[str]`, `series: list[(nombre, valores)]`, `maximo: float` | `str` (HTML) |
| `barra_segmentada(partes)` | Una barra dividida en partes con su cantidad y porcentaje. | `partes: list[(nombre, cantidad, color)]` | `str` (HTML) |
| `seccion(titulo, explicacion, contenido)` | Envuelve una gráfica con su título y su explicación. | tres `str` | `str` (HTML) |
| `justificacion(res, elegido)` | Escribe los argumentos de la elección comparando los números de la validación. | `res: pd.DataFrame`, `elegido: str` | `str` (lista HTML) |
| `generar(dir_reportes, ruta_ventanas)` | Lee todos los archivos y arma la página completa. Si no existe `validacion_modelos.csv`, se detiene y pide correr `entrenar.py`. | `dir_reportes: Path`, `ruta_ventanas: Path` | `str` (HTML completo) |
| `main()` | Lee los argumentos (`--reportes`, `--ventanas`, `--abrir`), guarda `reports/reporte_modelos.html` y lo abre si se pidió. | — | `None` |

#### Flujo de entrenamiento B: videos organizados en carpetas (`data-video/`)

Guía completa en `docs/ENTRENAR_CON_VIDEOS.md`. Reemplaza los pasos 1 y 2; los pasos 3 y 4 son los mismos.

#### `scripts/importar_carpeta.py`

**¿Qué hace?** Procesa una carpeta con una subcarpeta por clase. Para cada video: (1) extrae el esqueleto y una «firma» del fondo, en **paralelo** con varios procesos y retomando donde iba si se interrumpe; (2) en videos largos de caída busca el momento de la caída; (3) agrupa los videos por escena; (4) reserva escenas completas para la prueba final. El resultado es `data/videos_carpeta.csv`, una fila por video, que se puede abrir en Excel (la columna `usar` decide qué videos entran). Si se vuelve a ejecutar, **conserva** lo que se cambió a mano (`usar`, marcas revisadas y split).

| Función | ¿Qué hace? | Parámetros | Devuelve |
| --- | --- | --- | --- |
| `extraer_video(ruta_video, ruta_salida)` | Igual que `extraer` del paso 1, pero además toma 6 frames repartidos en el video, los pasa a gris y 32×18 para la firma de escena, y guarda la duración. Corrige fps inválidos (usa 30). | `ruta_video: str`, `ruta_salida: str` | `str`: mensaje de error, o `""` si todo salió bien |
| `main()` | Ejecuta los cuatro pasos y muestra un resumen (videos por split y clase, escenas, clips cortos, videos con poca detección y caídas dudosas). | — (argumentos `--carpeta`, `--procesos`, `--prueba`, `--parecido-escena`, `--rehacer-split`, `--limite`) | `None` |

#### `scripts/revisar_caidas.py`

**¿Qué hace?** Herramienta visual para **confirmar o corregir** el momento de la caída que se marcó automáticamente. Reproduce cada video con una barra de tiempo y las marcas de inicio y fin; el borde se pone rojo durante la caída. Teclas: ESPACIO pausa, A/D retrocede/avanza, I marca el inicio, F el fin, ENTER guarda, X excluye el video, N/B siguiente/anterior, Q sale. Guarda en `data/videos_carpeta.csv` después de cada video.

| Función | ¿Qué hace? | Parámetros | Devuelve |
| --- | --- | --- | --- |
| `cargar_frames(ruta, ancho=720)` | Carga todos los frames del video reducidos a 720 px. | `ruta: Path`, `ancho: int` | `(frames: list[np.ndarray], fps: float)` |
| `dibujar(frame, t, dur, ini, fin, titulo, pausa)` | Dibuja sobre el frame la barra de tiempo, las marcas, el título y el borde rojo si el instante está dentro de la caída. | `frame`, `t: float`, `dur: float`, `ini`, `fin` (float o None), `titulo: str`, `pausa: bool` | `np.ndarray` (imagen nueva) |
| `revisar_video(ruta, ini, fin, titulo)` | Bucle interactivo de un video; atiende las teclas. | `ruta: Path`, `ini`, `fin`, `titulo: str` | Tupla con la acción: `("guardar", ini, fin)`, `("excluir",)`, `("siguiente",)`, `("anterior",)` o `("salir",)` |
| `main()` | Elige los videos pendientes (de caída, en uso, largos y no revisados; con opciones `--todos`, `--solo-dudosos`, `--incluir-cortos`), los recorre y guarda cada decisión. | — | `None` |

#### `scripts/construir_dataset_carpeta.py`

**¿Qué hace?** Construye `data/processed/ventanas.csv` (la misma tabla que usan `entrenar.py` y `evaluar_prueba.py`) con una **selección** de los videos importados. Los filtros se combinan: columna `usar`, `--lista archivo.txt`, `--clases`, `--escenas`, `--excluir-escenas`, `--solo-cortos`, `--solo-largos`, `--max-por-clase N`, `--min-deteccion` (por defecto 50 %), `--solo-revisados`. Con `--sumar-grabados` agrega también los videos del flujo A. La escena se guarda en la columna `persona` para que `GroupKFold` funcione igual. Guarda la lista de videos usados en `data/processed/seleccion_videos.csv`.

| Función | ¿Qué hace? | Parámetros | Devuelve |
| --- | --- | --- | --- |
| `seleccionar(lista, args)` | Aplica todos los filtros pedidos. `--max-por-clase` elige al azar con semilla fija. | `lista: pd.DataFrame`, `args` (argumentos) | `pd.DataFrame` con los videos elegidos |
| `ventanas_grabados()` | Ventanas del flujo A (`data/etiquetas.csv`), igual que `construir_dataset.py`, marcadas con `origen="grabados"`. | — | `list[dict]` |
| `main()` | Selecciona, genera las ventanas con `ventanas_de_fila`, avisa qué videos de caída no aportaron ninguna ventana de caída y guarda la tabla y el resumen. | — | `None` |

#### Utilidades

| Script | ¿Qué hace? | Funciones |
| --- | --- | --- |
| `grabar_video.py` | Graba videos de entrenamiento con el celular. Mide los fps reales de la cámara, guarda el video en `data/raw/videos/` con nombre `persona_actividad_fecha.mp4` y, mientras graba, permite marcar con **I** el inicio y **F** el fin de cada caída. Al terminar (**Q**) agrega las filas a `data/etiquetas.csv`. Con `--prueba` reserva el video para la prueba final. | `main()`: argumentos `--persona`, `--actividad`, `--prueba`, `--camara`; devuelve `None` |
| `listar_camaras.py` | Muestra las cámaras que ve el computador con su resolución, para saber el índice de DroidCam y escribirlo en `.env`. | Solo código principal; usa `listar_camaras()` |
| `probar_telegram.py` | Sin `TELEGRAM_CHAT_ID`: muestra los chats que le escribieron al bot para copiar el id. Con él: envía un mensaje de prueba. | Solo código principal |
| `probar_voz.py` | Genera los audios si faltan (`--forzar` los rehace), reproduce la primera pregunta y escucha 8 s para probar el micrófono y la interpretación. | Solo código principal |

---

### 3.7 Pruebas automáticas: `tests/`

Se ejecutan con `python -m pytest tests`. No necesitan cámara ni videos: usan **esqueletos sintéticos**.

#### `tests/sinteticos.py`

**¿Qué hace?** Genera secuencias artificiales de esqueletos con el mismo formato que MediaPipe (de pie, caída, sentarse, acostarse, agacharse). Solo sirven para comprobar que el código funciona, **no para entrenar**.

| Función | ¿Qué hace? | Parámetros | Devuelve |
| --- | --- | --- | --- |
| `esqueleto(cadera_x, cadera_y, angulo_grados, torso=0.18)` | Construye un esqueleto de 33 puntos con la cadera en (x, y) y el torso inclinado el ángulo dado (0° = de pie). | `cadera_x`, `cadera_y`, `angulo_grados`, `torso` (tamaño) | `np.ndarray (33, 4)` |
| `_suave(x)` | Curva `x²` limitada a [0, 1]: acelera como una caída real. | `x` | `np.ndarray` |
| `secuencia(tipo, duracion=20, fps=15, t_evento=8, rng=None, torso=0.18)` | Genera la secuencia completa de una actividad, con un poco de ruido aleatorio. | `tipo: str` (`caida`, `sentarse`, `acostarse`, `agacharse`, `de_pie`), duración, fps, momento del evento, generador aleatorio, tamaño | `(t, esqueletos (N, 33, 4), (inicio, fin) del evento)` |

#### `tests/test_basico.py`

| Prueba | Qué comprueba |
| --- | --- |
| `test_caida_vs_de_pie` | Una caída tiene más velocidad de cadera, más ángulo final y más aspecto final que estar de pie |
| `test_acostarse_es_mas_lento_que_caer` | La cadera baja al menos el doble de rápido al caer que al acostarse |
| `test_ventana_sin_persona_devuelve_none` | Sin persona no se calculan variables |
| `test_independiente_de_la_distancia` | La misma caída cerca y lejos de la cámara da variables parecidas (gracias a la normalización por el torso) |
| `test_etiquetas_de_ventana` | Las reglas de etiquetado (1, 0, zona gris) funcionan |
| `test_regla_fija_detecta_caida_sintetica` | La regla fija da más probabilidad a una caída que a estar de pie |
| `test_umbral_por_costo_prefiere_recall` | Con FN 10 veces más caro, el umbral elegido detecta todas las caídas |
| `test_falsas_alarmas_por_hora` | El conteo de alarmas respeta el periodo refractario de 30 s |
| `test_interpretar_respuestas` | «Sí, estoy bien» → bien; «no estoy bien», «¡Ayuda!», «me caí» → ayuda; «hola» → nada |

#### `tests/test_carpeta.py`

| Prueba | Qué comprueba |
| --- | --- |
| `test_clases_por_nombre_de_carpeta` | Reconoce bien qué carpetas son de caída |
| `test_listar_videos` | Lista solo videos y distingue `.avi` de `.mp4` con el mismo número |
| `test_buscar_caida_encuentra_el_momento` | Encuentra el momento de una caída sintética y no encuentra nada en una persona de pie |
| `test_escenas_y_prueba` | Agrupa por fondo y resolución; una escena nunca queda partida entre entrenamiento y prueba |
| `test_ventanas_clip_corto_y_largo` | Clip corto → una ventana; video largo con caída → ventanas 0 y 1; video largo sin momento → ninguna |

---

## 4. Los modelos

El sistema usa **dos tipos de modelos** en cadena:

```
Imagen ──► [Modelo 1: MediaPipe Pose, preentrenado] ──► 33 puntos ──► 9 variables ──► [Modelo 2: clasificador entrenado] ──► P(caída)
```

### 4.1 Modelo de visión: MediaPipe Pose Landmarker (lite)

| | |
| --- | --- |
| **Qué es** | Red neuronal convolucional de Google (familia BlazePose) que localiza 33 puntos del cuerpo en una imagen. Trabaja en dos etapas: un detector encuentra a la persona y luego otra red estima los puntos. En modo VIDEO sigue a la persona entre frames, lo que la hace más rápida y estable. |
| **Para qué se usa** | Convertir cada imagen (cientos de miles de píxeles) en 33 puntos con coordenadas. Es el «extractor de características». |
| **En qué es bueno** | Corre en tiempo real en la CPU de un portátil, sin tarjeta gráfica. Funciona con ropa, fondos e iluminaciones variadas porque fue entrenado con muchísimas imágenes. Es gratuito y pesa unos 5 MB. |
| **Por qué se eligió** | Es **transfer learning** (semana 8): aprovechar un modelo ya entrenado con millones de ejemplos en lugar de entrenar una red desde cero, algo imposible con unos cientos de videos. Además protege la privacidad: el clasificador solo ve puntos, no la cara ni la casa. Se usa la versión *lite* (la más liviana) porque la prioridad es el tiempo real. |
| **¿Se entrena?** | No. Está congelado. |

### 4.2 Clasificadores que se comparan en `entrenar.py`

Todos reciben las **9 variables** de una ventana y devuelven la **probabilidad de caída**. Los cuatro modelos entrenables usan `class_weight="balanced"` (o `"balanced_subsample"`): como hay muchas menos ventanas de caída que normales, se les da más peso a las caídas para que el modelo no las ignore.

| # | Modelo | Tipo | Configuración en el código |
| --- | --- | --- | --- |
| 1 | Clase mayoritaria | Línea base trivial | `DummyClassifier(strategy="most_frequent")` |
| 2 | Regla fija | Línea base heurística | `LineaBaseHeuristica()` |
| 3 | Regresión logística | Lineal | `StandardScaler` + `LogisticRegression(class_weight="balanced", max_iter=2000)` |
| 4 | Árbol de decisión | Árbol | `StandardScaler` + `DecisionTreeClassifier(max_depth=4, class_weight="balanced")` |
| 5 | Random forest | Ensamble (bagging) | `StandardScaler` + `RandomForestClassifier(n_estimators=200, min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=-1)` |
| 6 | Gradient boosting | Ensamble (boosting) | `StandardScaler` + `HistGradientBoostingClassifier(class_weight="balanced")` |

#### 1. Clase mayoritaria (`DummyClassifier`)

- **Qué hace:** siempre predice la clase más frecuente («no caída»). No mira las variables.
- **Para qué se usa:** es el **piso mínimo**. Muestra que la exactitud engaña: tendría exactitud alta y recall 0.
- **Por qué está:** cualquier modelo útil debe superarlo con claridad. No puede ser elegido como modelo final.

#### 2. Regla fija (`LineaBaseHeuristica`)

- **Qué hace:** «caída» si la cadera bajó rápido **y** el torso quedó inclinado **y** la persona quedó quieta.
- **Para qué se usa:** responde «¿por qué IA y no un `if`?». También es el detector de respaldo cuando aún no hay modelo entrenado.
- **En qué es buena:** es simple, explicable y no necesita datos.
- **Limitaciones:** los umbrales (2,5; 50°; 0,5) se eligieron a mano; no se adapta a cámaras, alturas o tipos de caída distintos.
- **Por qué está:** si ningún modelo entrenado le gana, eso es un hallazgo y se reporta.

#### 3. Regresión logística

- **Qué es:** calcula una suma ponderada de las variables y la pasa por la función sigmoide para obtener una probabilidad entre 0 y 1: `P(caída) = 1 / (1 + e^-(w·x + b))`.
- **Para qué se usa:** es el modelo de aprendizaje más simple; sirve de referencia entrenable.
- **En qué es buena:** rápida, estable con pocos datos, difícil de sobreajustar, da probabilidades bien calibradas y es interpretable (el signo y tamaño de cada coeficiente dicen cómo influye cada variable).
- **Limitación:** solo traza fronteras lineales; no capta combinaciones como «rápido **y** horizontal» a menos que se sumen bien.
- **Por qué `StandardScaler`:** las variables tienen escalas distintas (grados frente a torsos por segundo); estandarizarlas (media 0, desviación 1) hace que la optimización converja y que los coeficientes sean comparables.

#### 4. Árbol de decisión (`max_depth=4`)

- **Qué es:** una serie de preguntas sí/no sobre las variables (por ejemplo, «¿`angulo_torso_final` > 55°?»), organizadas en forma de árbol. La hoja final da la proporción de caídas.
- **Para qué se usa:** modelo no lineal y fácil de explicar; se puede dibujar y mostrar al jurado.
- **En qué es bueno:** capta reglas tipo «si… y si…», no necesita escalar las variables y es totalmente interpretable. Es la versión «aprendida» de la regla fija: los umbrales los elige con los datos.
- **Limitación:** un solo árbol es inestable (cambia mucho con pocos datos distintos) y sobreajusta si es profundo; por eso se limita a 4 niveles (máximo 16 hojas).

#### 5. Random forest (200 árboles)

- **Qué es:** un **ensamble** de 200 árboles. Cada árbol se entrena con una muestra aleatoria de las ventanas (bootstrap) y en cada división solo mira algunas variables al azar. La probabilidad final es el promedio de los 200 árboles (*bagging*).
- **Para qué se usa:** obtener la capacidad no lineal de los árboles sin su inestabilidad.
- **En qué es bueno:** muy robusto con datos tabulares, resistente al ruido y al sobreajuste, casi no necesita ajustar parámetros, y da la **importancia de cada variable**. `min_samples_leaf=2` evita hojas con un solo ejemplo; `n_jobs=-1` usa todos los núcleos del procesador.
- **Limitación:** más lento y pesado que un solo árbol; menos interpretable.

#### 6. Gradient boosting (`HistGradientBoostingClassifier`)

- **Qué es:** también un ensamble de árboles, pero construidos **en secuencia**: cada árbol nuevo corrige los errores de los anteriores (*boosting*). La versión «Hist» agrupa los valores de cada variable en intervalos (histogramas), lo que la hace muy rápida.
- **Para qué se usa:** suele ser el modelo con mejor desempeño en datos tabulares.
- **En qué es bueno:** gran precisión, rápido incluso con miles de ventanas, maneja valores faltantes de forma nativa y tiene parada temprana automática con muchos datos.
- **Limitación:** con pocos datos puede sobreajustar; es el menos interpretable.

### 4.3 ¿Por qué se usaron estos modelos?

1. **El problema es de datos tabulares pequeños.** Después de MediaPipe, cada ventana son solo 9 números. Para eso, los modelos clásicos de scikit-learn funcionan muy bien, entrenan en segundos y no requieren GPU. Una red neuronal profunda necesitaría muchos más videos.
2. **Cubren el espectro de complejidad del curso (semana 5):** de lo más simple a lo más potente: lineal (logística) → árbol interpretable → ensamble por bagging (random forest) → ensamble por boosting (gradient boosting). Así se puede ver si la complejidad extra realmente mejora los resultados.
3. **Comparación honesta con líneas base:** la clase mayoritaria y la regla fija muestran cuánto aporta el aprendizaje.
4. **Interpretabilidad:** en un sistema de salud es importante explicar por qué se disparó una alerta. Todos estos modelos permiten ver qué variables pesan más (`reports/importancia_variables.csv`).
5. **Tiempo real:** predecir con cualquiera de ellos tarda microsegundos, así que no frena el análisis de 15 fps.
6. **Datos desbalanceados:** todos aceptan `class_weight`, que compensa que haya pocas caídas.

### 4.4 Otros modelos preentrenados que usa el sistema (no se entrenan)

| Servicio | Para qué | Dónde |
| --- | --- | --- |
| **edge-tts** (voces neuronales de Microsoft) | Generar una vez los audios de las preguntas | `src/alerts/voz.py` |
| **Reconocimiento de voz de Google** (vía `SpeechRecognition`) | Transcribir la respuesta de la persona | `src/alerts/escucha.py` |

---

## 5. Métricas y cómo se elige el modelo

### 5.1 Métricas

Con VP = caídas detectadas, FN = caídas no detectadas, FP = falsas alarmas, VN = normales bien clasificadas:

| Métrica | Fórmula | Qué significa aquí |
| --- | --- | --- |
| **Recall (sensibilidad)** | VP / (VP + FN) | De todas las caídas reales, cuántas detectó. **La más importante**: una caída no detectada puede ser grave. |
| **Precisión** | VP / (VP + FP) | De todas las alarmas, cuántas eran caídas reales. |
| **F2** | 5 · P · R / (4 · P + R) | Combina precisión y recall dando **4 veces más peso al recall** (β = 2). Es el criterio para elegir el modelo. |
| **AP (precisión promedio)** | Área bajo la curva precisión-recall | Calidad del modelo con **todos** los umbrales posibles, no solo uno. Se usa para desempatar. |
| **Falsas alarmas por hora** | Alarmas en videos sin caídas / horas | Mide la molestia real para el usuario y el cuidador. |

### 5.2 Validación cruzada por persona (`GroupKFold`)

Si las ventanas de una misma persona (o escena) aparecen en entrenamiento y en validación, el modelo «reconoce» a la persona y los resultados salen inflados. `GroupKFold` agrupa por persona: en cada pliegue, unas personas sirven para entrenar y **otras distintas** para validar. Así la métrica estima el desempeño con alguien que el sistema nunca vio, que es lo que pasará en la realidad.

Además hay una **prueba final** con personas o escenas reservadas desde el inicio (`split = prueba`), que solo se usa una vez en `evaluar_prueba.py`.

### 5.3 Umbral por costo

Un clasificador da una probabilidad; el umbral decide a partir de cuánto se considera caída. En vez de usar 0,5, se elige el umbral que minimiza:

```
costo = 10 × (caídas no detectadas) + 1 × (falsas alarmas)
```

No detectar una caída se considera 10 veces peor que una falsa alarma (se puede cambiar con `COSTO_FN` y `COSTO_FP` en `.env`). Una falsa alarma además es barata en este sistema, porque la verificación por voz la filtra antes de molestar al cuidador.

### 5.4 Regla de elección

1. Se descarta «Clase mayoritaria».
2. Se ordena por **F2 medio** (y luego por AP).
3. El primero se reentrena con todas las ventanas de entrenamiento y se guarda con su umbral.
4. Si el elegido es la regla fija, el script avisa que ningún modelo entrenado le ganó.


### 5.5 Datos que genera el proyecto para justificar la elección

Al ejecutar `entrenar.py` y `evaluar_prueba.py` se crean estos archivos en `reports/`:

| Archivo | Lo genera | Qué contiene | Para qué sirve en la exposición |
| --- | --- | --- | --- |
| Tabla en la terminal | `entrenar.py` | Los 6 modelos con recall, precisión y F2 (media ± desviación), AP, umbral y falsas alarmas/h | Vista rápida de la comparación |
| `validacion_modelos.csv` | `entrenar.py` | La misma comparación con todos los decimales (se abre en Excel) | **Tabla principal**: por qué se eligió ese modelo y no los otros |
| `modelo_elegido.json` | `entrenar.py` | Nombre del modelo ganador, umbral, variables, fecha y sus métricas de validación | Registro del modelo que usa la aplicación |
| `curvas_pr.png` | `entrenar.py` | Curvas precisión-recall de todos los modelos (el elegido con línea gruesa) y la línea del azar | Gráfica para mostrar qué modelo queda por encima de los demás |
| `importancia_variables.csv` | `entrenar.py` | Peso de cada una de las 9 variables en el modelo elegido | Explicar en qué se fija el modelo |
| `curva_aprendizaje.png` | `entrenar.py --curva-aprendizaje` | F2 en entrenamiento y validación según la cantidad de datos | Mostrar si hay sobreajuste o si harían falta más videos |
| `prueba_final.json` | `evaluar_prueba.py` | Modelo elegido frente a la regla fija con personas nuevas: recall, precisión, F2, AP, falsas alarmas/h y matriz de confusión (VP, FN, FP, VN) | Resultado final e imparcial |
| `reporte_modelos.html` | `generar_reporte_html.py` | Todas las comparaciones anteriores en gráficas de barras, con la justificación escrita | **Capturas para la presentación** (ver sección 3.6) |

**Cómo argumentar la elección con estos datos**

1. **Por qué ese modelo:** tiene el F2 medio más alto en `validacion_modelos.csv` (criterio del código; si hay empate, el AP). Su curva en `curvas_pr.png` queda por encima de las demás.
2. **Por qué no los otros:** comparar fila por fila. Por ejemplo, la clase mayoritaria tiene recall 0; la regla fija, menor F2 o más falsas alarmas/h. Si un modelo tiene F2 parecido pero mayor desviación, es menos estable entre personas.
3. **Por qué IA y no una regla:** la diferencia entre el modelo elegido y la «Regla fija», tanto en validación como en `prueba_final.json`.
4. **Honestidad:** si la diferencia de F2 entre el primero y el segundo es menor que su desviación, los dos son prácticamente equivalentes y vale la pena decirlo.

**Lo que el proyecto no guarda** (se puede obtener aparte si el profesor lo pide): la matriz de confusión de cada modelo en la validación (solo se guarda la del modelo elegido en la prueba final), la prueba final de los modelos no elegidos, y los tiempos de entrenamiento y de predicción.

---

## 6. Diagramas de arquitectura

Los diagramas están en formato **Mermaid**. Se ven como dibujos en GitHub, en VS Code (extensión «Markdown Preview Mermaid Support») y en el archivo HTML que acompaña este documento. También se pueden pegar en <https://mermaid.live> para exportarlos como imagen.

| Diagrama | Qué muestra | Tipo (UML u otro) |
| --- | --- | --- |
| 6.1 Casos de uso | Quién usa el sistema y para qué | UML · comportamiento |
| 6.2 Arquitectura en capas | La organización general en tres capas | Arquitectura |
| 6.3 Componentes | Los módulos y cómo dependen entre sí | UML · estructura |
| 6.4 Clases | Las clases con atributos, métodos y relaciones | UML · estructura |
| 6.5 Estados | La máquina de estados del agente | UML · comportamiento |
| 6.6 Secuencia: detección y alerta | Los mensajes entre objetos cuando hay una caída | UML · interacción |
| 6.7 Actividad: entrenamiento | El flujo de pasos para entrenar el modelo | UML · comportamiento |
| 6.8 Actividad: procesamiento de un frame | Qué pasa con cada imagen en el bucle principal | UML · comportamiento |
| 6.9 Flujo de datos | Cómo se transforman los datos de video a modelo | DFD |
| 6.10 Despliegue | En qué hardware y servicios corre cada parte | UML · estructura |

### 6.1 Diagrama de casos de uso

```mermaid
flowchart LR
    PM(["👤 Persona monitoreada"])
    CU(["👤 Cuidador"])
    EQ(["👤 Equipo de desarrollo"])

    subgraph SIS["Sistema de detección de caídas"]
        UC1(("Ser monitoreada<br/>por la cámara"))
        UC2(("Responder la<br/>verificación por voz"))
        UC3(("Cancelar con botón<br/>o tecla C"))
        UC4(("Recibir alerta con<br/>video por Telegram"))
        UC5(("Grabar y etiquetar<br/>videos"))
        UC6(("Importar y revisar<br/>videos por carpetas"))
        UC7(("Entrenar y comparar<br/>modelos"))
        UC8(("Evaluar con la<br/>prueba final"))
        UC9(("Configurar cámara,<br/>voz y Telegram"))
    end

    PM --- UC1
    PM --- UC2
    PM --- UC3
    CU --- UC4
    EQ --- UC5
    EQ --- UC6
    EQ --- UC7
    EQ --- UC8
    EQ --- UC9
    UC1 -. "«include»" .-> UC2
    UC2 -. "«extend» sin respuesta" .-> UC4
```

### 6.2 Arquitectura en capas

```mermaid
flowchart TB
    subgraph E["Entrada"]
        CAM["📱 Cámara del celular<br/>(DroidCam por USB)"]
        MIC["🎤 Micrófono"]
        UI_IN["⌨️ Teclado / 🖱️ Botón"]
    end

    subgraph C1["Capa 1 · Monitoreo"]
        POSE["MediaPipe Pose<br/>33 puntos por frame"]
        VENT["Ventana deslizante<br/>últimos 2 s"]
        VAR["9 variables cinemáticas"]
        CLF["Clasificador entrenado<br/>P(caída)"]
        POSE --> VENT --> VAR --> CLF
    end

    subgraph C2["Capa 2 · Verificación"]
        VOZ["Pregunta por voz<br/>(hasta 3 veces)"]
        ESC["Escucha e interpreta<br/>la respuesta"]
        VOZ --> ESC
    end

    subgraph C3["Capa 3 · Alerta"]
        CLIP["Clip .mp4<br/>(8 s antes + 4 s después)"]
        TG["Mensaje y video<br/>por Telegram"]
        CLIP --> TG
    end

    CAM --> POSE
    CLF -- "P ≥ umbral" --> VOZ
    MIC --> ESC
    UI_IN -- "estoy bien" --> ESC
    ESC -- "sin respuesta o «ayuda»" --> CLIP
    ESC -- "«estoy bien»" --> POSE
    TG --> CUID["📲 Celular del cuidador"]
```

### 6.3 Diagrama de componentes

```mermaid
flowchart LR
    subgraph APP["src/app.py · Aplicacion"]
        SM["Máquina de estados<br/>+ interfaz OpenCV"]
    end

    subgraph VISION["src/vision"]
        CAMARA["camara.py<br/>Camara"]
        POSE["pose.py<br/>DetectorPose"]
        BUFFER["buffer.py<br/>BufferVideo · GrabacionEvento"]
    end

    subgraph ML["src/ml"]
        DET["detector.py<br/>DetectorCaidas · VentanaDeslizante"]
        VARS["variables.py<br/>variables_ventana"]
        LB["linea_base.py<br/>LineaBaseHeuristica"]
        VENT["ventanas.py"]
        CARP["carpeta.py"]
        EVAL["evaluacion.py"]
    end

    subgraph ALERTS["src/alerts"]
        VERIF["verificador.py<br/>Verificador (hilo)"]
        VOZ["voz.py<br/>Voz"]
        ESC["escucha.py<br/>Escucha"]
        TELE["telegram.py"]
    end

    CONFIG["config.py<br/>CONFIG"]

    subgraph SCRIPTS["scripts/ (entrenamiento)"]
        S1["extraer_esqueletos · importar_carpeta"]
        S2["construir_dataset · construir_dataset_carpeta"]
        S3["entrenar"]
        S4["evaluar_prueba"]
    end

    subgraph EXT["Externos"]
        MP[("MediaPipe<br/>.task")]
        SK[("scikit-learn")]
        JOB[("models/<br/>modelo_caidas.joblib")]
        TGAPI[("API de Telegram")]
        GSR[("Google Speech")]
        FF[("ffmpeg")]
    end

    SM --> CAMARA & POSE & BUFFER & DET & VERIF & TELE
    SM -.-> CONFIG
    POSE --> MP
    DET --> VARS & LB
    DET -- "carga" --> JOB
    VERIF --> VOZ & ESC
    ESC --> GSR
    TELE --> TGAPI
    BUFFER --> FF
    VENT --> VARS
    CARP --> VENT
    S1 --> POSE
    S2 --> VENT & CARP
    S3 --> EVAL & SK
    S3 -- "guarda" --> JOB
    S4 --> EVAL
```

### 6.4 Diagrama de clases

```mermaid
classDiagram
    direction LR

    class Config {
        <<dataclass frozen>>
        +int camara_indice
        +int ancho_proceso
        +float fps_objetivo
        +float ventana_s
        +float post_s
        +float paso_s
        +float buffer_s
        +float post_evento_s
        +int intentos
        +float espera_respuesta_s
        +float cooldown_s
        +str telegram_token
        +str telegram_chat_id
        +float costo_falso_negativo
        +float costo_falso_positivo
        +int semilla
    }

    class Aplicacion {
        +Config cfg
        +str estado
        +float prob
        +Event cancelado
        +Aplicacion(args)
        +ejecutar()
        -_actualizar(t, aspecto)
        -_iniciar_verificacion(t, prob)
        -_tarea_alerta(frames, motivo, prob)
        -_volver_a_monitoreo(mensaje)
        -_dibujar_panel(img, t)
        -_clic(evento, x, y, flags, param)
    }

    class Camara {
        +int indice
        +int ancho_proceso
        +leer() tuple
        +cerrar()
    }

    class DetectorPose {
        +procesar(frame_bgr, t_s) ndarray
        +cerrar()
    }

    class BufferVideo {
        +float segundos
        +int calidad
        +agregar(t, frame)
        +congelar() list
    }

    class GrabacionEvento {
        +list frames
        +float hasta_t
        +completa bool
        +agregar(t, frame)
    }

    class VentanaDeslizante {
        +float ventana_s
        +agregar(t, esqueleto)
        +limpiar()
        +arreglos() tuple
    }

    class DetectorCaidas {
        +modelo
        +float umbral
        +str nombre
        +float ventana_s
        +float post_s
        +probabilidad(t, esqueletos, aspecto) float
    }

    class LineaBaseHeuristica {
        +float vel_cadera
        +float angulo_final
        +float movimiento
        +fit(X, y)
        +predict_proba(X) ndarray
        +predict(X) ndarray
    }

    class BaseEstimator {
        <<scikit-learn>>
    }
    class ClassifierMixin {
        <<scikit-learn>>
    }

    class Verificador {
        +int intentos
        +float espera_s
        +str resultado
        +run()
        -_verificar() str
    }

    class Thread {
        <<threading>>
    }

    class Voz {
        +Path directorio
        +decir(clave)
    }

    class Escucha {
        +str idioma
        +escuchar(max_espera_s) str
    }

    class telegram {
        <<módulo>>
        +enviar_mensaje(token, chat_id, texto)
        +enviar_video(token, chat_id, ruta, texto)
        +chats_recientes(token) list
    }

    Aplicacion --> Config : usa
    Aplicacion *-- Camara
    Aplicacion *-- DetectorPose
    Aplicacion *-- BufferVideo
    Aplicacion *-- VentanaDeslizante
    Aplicacion *-- DetectorCaidas
    Aplicacion *-- Voz
    Aplicacion o-- Escucha : opcional
    Aplicacion o-- GrabacionEvento : durante un evento
    Aplicacion o-- Verificador : durante un evento
    Aplicacion ..> telegram : envía alerta
    BufferVideo ..> GrabacionEvento : congelar()
    DetectorCaidas o-- LineaBaseHeuristica : si no hay modelo
    LineaBaseHeuristica --|> BaseEstimator
    LineaBaseHeuristica --|> ClassifierMixin
    Verificador --|> Thread
    Verificador --> Voz
    Verificador --> Escucha
```

### 6.5 Diagrama de estados del agente

```mermaid
stateDiagram-v2
    direction TB
    [*] --> MONITOREO : inicia la aplicación

    MONITOREO --> VERIFICANDO : P(caída) ≥ umbral

    state VERIFICANDO {
        [*] --> Preguntar
        Preguntar --> Escuchar : pregunta n
        Escuchar --> Preguntar : silencio (n < 3)
    }

    VERIFICANDO --> MONITOREO : estoy bien
    VERIFICANDO --> ALERTA : ayuda o sin respuesta
    ALERTA --> COOLDOWN : alerta enviada
    COOLDOWN --> MONITOREO : pasan 60 s
    MONITOREO --> [*] : tecla Q

    note right of MONITOREO
        Cada 0,25 s calcula P(caída)
        con la ventana de los últimos 2 s
    end note
    note right of ALERTA
        Espera 4 s más de video,
        exporta el clip y lo envía
    end note
```

### 6.6 Diagrama de secuencia: detección, verificación y alerta

```mermaid
sequenceDiagram
    autonumber
    actor P as Persona
    participant CAM as Camara
    participant APP as Aplicacion
    participant POSE as DetectorPose
    participant VD as VentanaDeslizante
    participant DET as DetectorCaidas
    participant BUF as BufferVideo
    participant VER as Verificador (hilo)
    participant VOZ as Voz
    participant ESC as Escucha
    participant TG as Telegram
    actor C as Cuidador

    loop Cada frame (~15 fps)
        APP->>CAM: leer()
        CAM-->>APP: (t, frame)
        APP->>POSE: procesar(frame, t)
        POSE-->>APP: esqueleto (33×4)
        APP->>BUF: agregar(t, frame)
        APP->>VD: agregar(t, esqueleto)
        APP->>DET: probabilidad(ventana)
        DET-->>APP: P(caída)
    end

    Note over APP: P ≥ umbral → estado VERIFICANDO
    APP->>BUF: congelar()
    BUF-->>APP: frames previos (GrabacionEvento)
    APP->>VER: start()

    loop Hasta 3 intentos
        VER->>VOZ: decir("pregunta_n")
        VOZ-->>P: «¿Estás bien?»
        VER->>ESC: escuchar(≤ 2 s)
        ESC-->>VER: texto / None
    end

    alt La persona dice «estoy bien» o pulsa el botón
        VER-->>APP: resultado = "bien"
        APP->>VOZ: decir("cancelado")
        Note over APP: vuelve a MONITOREO
    else Sin respuesta o «ayuda»
        VER-->>APP: resultado = "sin_respuesta" / "ayuda"
        Note over APP: estado ALERTA, espera el clip completo
        APP->>VOZ: decir("alerta")
        APP->>APP: exportar_mp4(frames)
        APP->>TG: enviar_video(token, chat_id, clip, texto)
        TG-->>C: ⚠️ Posible caída + video
        Note over APP: COOLDOWN 60 s → MONITOREO
    end
```

### 6.7 Diagrama de actividad: entrenamiento del modelo

```mermaid
flowchart TD
    INICIO(["Inicio"]) --> Q{"¿Cómo están<br/>los videos?"}

    Q -- "Grabados con grabar_video.py<br/>o listados en etiquetas.csv" --> A1["extraer_esqueletos.py<br/>MediaPipe → .npz por video"]
    A1 --> A2["construir_dataset.py<br/>ventanas de 2 s + etiquetas"]

    Q -- "En carpetas<br/>caida / no caida" --> B1["importar_carpeta.py<br/>esqueletos + escenas + momento de caída"]
    B1 --> B2{"¿Hay videos largos<br/>de caída dudosos?"}
    B2 -- "Sí" --> B3["revisar_caidas.py<br/>corregir inicio y fin a mano"]
    B3 --> B4
    B2 -- "No" --> B4["construir_dataset_carpeta.py<br/>filtros y selección"]

    A2 --> T["data/processed/ventanas.csv"]
    B4 --> T

    T --> E1["entrenar.py"]
    subgraph ENT["Dentro de entrenar.py"]
        E1 --> E2["Separar split = entrenamiento"]
        E2 --> E3["GroupKFold por persona/escena"]
        E3 --> E4["Para cada uno de los 6 modelos:<br/>probabilidades fuera de pliegue"]
        E4 --> E5["Umbral por costo<br/>(10·FN + 1·FP)"]
        E5 --> E6["Métricas: recall, precisión,<br/>F2, AP, falsas alarmas/h"]
        E6 --> E7["Elegir mayor F2"]
        E7 --> E8["Reentrenar con todo<br/>el entrenamiento"]
    end
    E8 --> M[("models/modelo_caidas.joblib")]
    E8 --> R[("reports/ tablas y gráficas")]

    M --> F["evaluar_prueba.py<br/>(una sola vez)"]
    F --> RF[("reports/prueba_final.json")]
    RF --> FIN(["Fin: usar el modelo en src/app.py"])
```

### 6.8 Diagrama de actividad: procesamiento de un frame en vivo

```mermaid
flowchart TD
    A(["Leer frame de la cámara"]) --> B{"¿Llegó imagen?"}
    B -- "No" --> B1{"¿Más de 100<br/>fallos seguidos?"}
    B1 -- "Sí" --> ERR(["Error: cámara desconectada"])
    B1 -- "No" --> A
    B -- "Sí" --> C{"¿Toca analizar?<br/>(límite 15 fps)"}
    C -- "No" --> A
    C -- "Sí" --> D["MediaPipe: esqueleto 33×4"]
    D --> E["Guardar frame en el buffer<br/>(y en la grabación del evento si hay)"]
    E --> F["Agregar esqueleto a la ventana de 2 s"]
    F --> G{"Estado = MONITOREO<br/>y pasaron 0,25 s?"}
    G -- "No" --> K
    G -- "Sí" --> H["Calcular 9 variables<br/>y P(caída)"]
    H --> I{"P ≥ umbral?"}
    I -- "Sí" --> J["Iniciar verificación por voz"]
    I -- "No" --> K
    J --> K["Dibujar esqueleto, estado,<br/>barra de P y botón"]
    K --> L{"¿Tecla?"}
    L -- "Q" --> SALIR(["Cerrar cámara y salir"])
    L -- "C" --> M["Cancelar: estoy bien"] --> A
    L -- "P" --> N["Simular caída"] --> A
    L -- "ninguna" --> A
```

### 6.9 Diagrama de flujo de datos

```mermaid
flowchart LR
    V[/"Video o cámara<br/>(frames BGR)"/] -->|"MediaPipe Pose"| S[/"Esqueletos<br/>(N, 33, 4)"/]
    S -->|"ventana 2 s, paso 0,25 s"| W[/"Ventana<br/>(~30 frames)"/]
    W -->|"variables_ventana"| X[/"9 variables"/]
    L[/"Etiquetas<br/>etiquetas.csv o carpetas"/] -->|"etiquetar"| Y[/"Etiqueta 0 / 1"/]
    X --> TAB[("ventanas.csv")]
    Y --> TAB
    TAB -->|"entrenar.py"| MOD[("modelo_caidas.joblib<br/>modelo + umbral")]
    X -->|"en vivo"| PRED{{"modelo.predict_proba"}}
    MOD --> PRED
    PRED --> P[/"P(caída)"/]
```

### 6.10 Diagrama de despliegue

```mermaid
flowchart LR
    subgraph CEL["📱 Celular (cámara)"]
        DC["App DroidCam"]
    end

    subgraph PC["💻 Computador Windows 10/11 · Python 3.11/3.12"]
        DCC["Cliente DroidCam<br/>(webcam virtual)"]
        subgraph PY["Proceso python -m src.app"]
            HILO1["Hilo principal<br/>cámara + MediaPipe + modelo + interfaz"]
            HILO2["Hilo Verificador<br/>voz + micrófono"]
            HILO3["Hilo de alerta<br/>ffmpeg + Telegram"]
        end
        FS[("Disco<br/>models/ · temp/clips · temp/voz · .env")]
        HW["🔊 Altavoz · 🎤 Micrófono · 🖥️ Pantalla"]
    end

    subgraph NUBE["☁️ Internet"]
        TGS["Servidores de Telegram<br/>api.telegram.org"]
        GS["Google Speech<br/>(reconocimiento de voz)"]
        ED["Microsoft Edge TTS<br/>(solo la primera vez)"]
        MPD["Google Storage<br/>(descarga del modelo de pose, 1 vez)"]
    end

    subgraph CUI["📲 Celular del cuidador"]
        TGA["App de Telegram"]
    end

    DC -- "USB" --> DCC
    DCC --> HILO1
    HILO1 <--> FS
    HILO2 <--> HW
    HILO2 -- "HTTPS" --> GS
    HILO3 -- "HTTPS" --> TGS
    TGS --> TGA
    HILO1 -. "solo la 1.ª vez" .-> ED
    HILO1 -. "solo la 1.ª vez" .-> MPD
```

---

## 7. Preguntas que puede hacer el jurado

**¿Por qué no entrenar una red neuronal con los videos directamente?**
Se necesitarían miles de videos y una GPU. Con MediaPipe (transfer learning) se reduce cada imagen a 33 puntos y luego a 9 variables con sentido físico; con eso bastan unos cientos de videos y un modelo clásico que entrena en segundos.

**¿Por qué ventanas de 2 segundos?**
Una caída dura menos de un segundo, pero hace falta ver un poco antes (de pie) y un poco después (en el suelo, quieto). 2 s cubren la caída completa; se evalúan cada 0,25 s para reaccionar rápido.

**¿Por qué F2 y no exactitud?**
Las caídas son raras: un modelo que nunca detecta nada tendría exactitud alta. F2 pesa más el recall, porque no detectar una caída es mucho peor que una falsa alarma.

**¿Qué pasa con las falsas alarmas?**
La Capa 2 (verificación por voz) las filtra: si la persona dice «estoy bien», el cuidador no recibe nada. Por eso se puede usar un umbral bajo que prioriza no perder caídas.

**¿Cómo evitan que el modelo «haga trampa» reconociendo a la persona?**
Con validación cruzada por persona (`GroupKFold`) y una prueba final con personas o escenas que nunca se usaron para entrenar. En los videos por carpetas, que no dicen quién aparece, se agrupan por escena (mismo fondo).

**¿Qué pasa si la persona está lejos o cerca de la cámara?**
Todas las distancias se dividen por la longitud del torso, así que las variables no cambian con la distancia (lo comprueba `test_independiente_de_la_distancia`).

**¿Qué pasa si no hay internet?**
La detección y la grabación del clip funcionan sin internet. El reconocimiento de voz y Telegram sí lo necesitan; sin reconocimiento, la persona puede cancelar con el botón o la tecla C, y sin Telegram el clip se guarda en `temp/clips`.

**¿Y la privacidad?**
Todo el análisis ocurre en el computador. El modelo de caídas solo ve puntos del esqueleto. El video sale de la casa únicamente cuando hay una alerta, y solo hacia el chat del cuidador.

**¿Por qué el agente es «basado en modelo»?**
Porque guarda un estado interno (MONITOREO, VERIFICANDO, ALERTA, COOLDOWN) y una memoria de los últimos segundos (ventana y buffer de video); su acción no depende solo de la imagen actual, como pasaría en un agente reactivo simple.
