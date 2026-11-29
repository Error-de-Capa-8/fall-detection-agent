# Sistema Inteligente de Detección de Caídas y Asistencia al Cuidador

Herramienta de monitoreo asistivo basada en visión por computador y aprendizaje automático para detectar caídas accidentales en adultos mayores o personas con movilidad reducida. El sistema opera bajo una arquitectura híbrida Edge-Cloud basada en eventos: procesa el esqueleto humano localmente para proteger la privacidad del hogar, verifica el estado del paciente mediante interacción multimodal (3 preguntas por voz y botón en pantalla) y notifica al cuidador con un clip de video en caso de no recibir respuesta.

---

## Estructura del Repositorio

| Carpeta / Archivo | Responsable | Propósito y contenido |
| :--- | :--- | :--- |
| **`.github/`** | Todo el equipo | Contiene `pull_request_template.md` para estandarizar las revisiones de código antes de fusionar a `main`. |
| **`docs/`** | Todo el equipo | Documentación técnica y diagramas de arquitectura en Mermaid (`ARQUITECTURA.md`). |
| **`data/raw/`** | Integrante 2 | Carpeta local para almacenar videos de prueba y datasets crudos (ignorada por Git para no subir archivos pesados). |
| **`data/processed/`** | Integrante 2 | Datasets tabulares limpios (`.csv`) con las variables cinemáticas extraídas de los esqueletos para entrenar y evaluar modelos. |
| **`models/`** | Integrante 2 | Almacena el clasificador supervisado entrenado (`modelo_caidas.pkl`) listo para inferencia en tiempo real. |
| **`notebooks/`** | Integrante 2 | Jupyter Notebooks con análisis exploratorio, implementación de la línea base (*baseline*), entrenamiento y métricas (*Recall*, *F2-Score*). |
| **`src/vision/`** | Integrante 1 | Módulo de percepción: lectura de cámara web/IP con OpenCV, extracción de 33 *landmarks* con MediaPipe Pose y gestión del buffer circular de video. |
| **`src/ml/`** | Integrante 2 | Módulo de inferencia: cálculo de características físicas (velocidad vertical, ángulo de torso, relación de aspecto) y función de predicción de caída. |
| **`src/alerts/`** | Integrante 3 | Módulo de verificación y notificación: síntesis de voz (`edge-tts`), reconocimiento de respuesta (`SpeechRecognition`) y envío del clip `.mp4` por WhatsApp Cloud API con *fallback*. |
| **`src/app.py`** | Integrante 4 | Aplicación principal en Streamlit que orquesta los hilos concurrentes, controla la máquina de estados (`MONITOREO`, `VERIFICANDO`, `ALERTA`, `COOLDOWN`) y renderiza la interfaz. |

---

## Instalación y Ejecución Local

1. **Clonar el repositorio:**
   ```bash
   git clone [https://github.com/Error-de-Capa-8/fall-detection-agent.git](https://github.com/Error-de-Capa-8/fall-detection-agent.git)
   cd fall-detection-agent
