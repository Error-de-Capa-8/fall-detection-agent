# Instrucciones: instalar, ejecutar y entrenar el detector de caídas

Guía paso a paso para Windows 10/11 con un celular Android conectado por USB.
Los comandos se escriben en **PowerShell**, dentro de la carpeta del repositorio.
En Linux, siga primero [INSTRUCCIONES_LINUX.md](INSTRUCCIONES_LINUX.md).

| Paso | Qué se hace | Una sola vez |
| --- | --- | --- |
| 1 | Instalar la app en el celular | Sí |
| 2 | Instalar los programas en el computador | Sí |
| 3 | Configurar el proyecto (librerías, Telegram, cámara, voz) | Sí |
| 4 | Ejecutar el detector | Cada vez |
| 5 | Entrenar el modelo con videos propios | Cuando haya datos nuevos |

---

## 1. En el celular

1. **DroidCam** (de Dev47Apps), desde Google Play. Es la app que envía la imagen de la cámara al computador.
2. **Activar la depuración USB** (DroidCam la necesita para funcionar por cable):
    1. Ajustes → Acerca del teléfono → tocar 7 veces **Número de compilación**. Aparece «Ahora eres desarrollador».
    2. Ajustes → Sistema → **Opciones de desarrollador** → activar **Depuración USB**.
       (La ruta cambia un poco según la marca; si no la encuentra, busque «depuración USB» en el buscador de Ajustes.)
3. **Telegram** en el celular del cuidador, que es quien recibirá las alertas.

## 2. En el computador

1. **Python 3.11 o 3.12 (64 bits)** desde <https://www.python.org/downloads/windows/>. El royecto solo funciona con esta versión.
   En el instalador, marque **«Add python.exe to PATH»**.
2. **Git** desde <https://git-scm.com/download/win> (para clonar el repositorio).
3. **Cliente de DroidCam para Windows** desde <https://www.dev47apps.com/droidcam/windows/>. El royecto solo funciona con esta versión.

NOTA: si se tiene la versión de Python 3.13 o más actual, debes usar "winget install Python.Python.3.12" 

### ¿Qué es el «cliente» de DroidCam?

DroidCam tiene dos partes. La app del celular toma la imagen y la envía por el cable. El **cliente** es el
programa de DroidCam que se instala en Windows: recibe esa imagen y crea una **cámara virtual**, que Windows
y cualquier programa (incluido este proyecto) ven como si fuera una webcam conectada. Sin el cliente abierto,
el computador solo ve el celular como un teléfono por USB, no como una cámara.

### Conectar el celular por USB

1. Conecte el celular con el cable y acepte el aviso **«¿Permitir depuración USB?»** en el celular.
2. Abra la app DroidCam en el celular.
3. Abra el cliente en el computador, elija la conexión **USB** (pulse el botón de actualizar si no aparece el
   celular) y pulse **Start**.
4. Deje el cliente abierto mientras use el detector.

Si el cliente no detecta el celular, puede faltar el driver USB del fabricante del celular
(ver la [ayuda de DroidCam](https://www.dev47apps.com/droidcam/connect/)).

---

## 3. Configurar el proyecto (una sola vez)

### 3.1 Descargar el código e instalar las librerías

```powershell
git clone https://github.com/Error-de-Capa-8/fall-detection-agent.git
cd fall-detection-agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

> En el caso de que tengas Python en un varsión mayor a 3.12 usa lo siuiente:

```powershell
winget install Python.Python.3.12
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

> Si PowerShell no deja activar el entorno, ejecute una vez
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` y repita la activación.
> Cada vez que abra una terminal nueva, active el entorno con `.\.venv\Scripts\Activate.ps1`.

> Para cerrar el .venv

```powershell
deactivate
```

> Si moviste la carpeta tines que hacer de nuevo el .venv, esto es lo que se debe ejecutar de nuevo
```powershell
Remove-Item -Recurse -Force .venv
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts/probar_voz.py
python -m src.app
```

### 3.2 Crear el archivo `.env`

```powershell
copy .env.ejemplo .env
```

Abra `.env` con un editor de texto. Ahí van el token de Telegram, el chat del cuidador y el índice de la cámara.
**El `.env` no se sube a GitHub** (ya está en `.gitignore`).

### 3.3 Crear el bot de Telegram

1. En Telegram, busque **@BotFather**, escríbale `/newbot` y siga las instrucciones (nombre y usuario del bot).
2. BotFather responde con un **token** del tipo `123456789:ABC...`. Péguelo en `.env`:
   `TELEGRAM_BOT_TOKEN=123456789:ABC...`
3. Desde el celular del **cuidador**, abra el bot que creó y escríbale `/start`.
4. En el computador:
   ```powershell
   python scripts/probar_telegram.py
   ```
   Muestra el id del chat. Cópielo en `.env` como `TELEGRAM_CHAT_ID=...`.
5. Vuelva a correr `python scripts/probar_telegram.py`: debe llegar un mensaje de prueba al celular del cuidador.

### 3.4 Encontrar el índice de la cámara del celular

Con DroidCam conectado:

```powershell
python scripts/listar_camaras.py
```

Normalmente `0` es la cámara del portátil y `1` la del celular. Escriba el índice del celular en `.env`
(`CAMARA_INDICE=1`). Si no está seguro, cierre el cliente de DroidCam, corra el script otra vez y vea cuál desaparece.

### 3.5 Probar el altavoz y el micrófono

```powershell
python scripts/probar_voz.py
```

La primera vez genera los audios de las preguntas (necesita internet), reproduce una pregunta por el altavoz y
le pide decir «estoy bien». Si no lo escucha, revise el micrófono predeterminado en
Configuración de Windows → Sistema → Sonido, o ponga otro índice en `MICROFONO_INDICE`.

---

## 4. Ejecutar el detector

```powershell
.\.venv\Scripts\Activate.ps1
python -m src.app
```

La primera vez descarga el modelo de pose de MediaPipe (unos 5 MB). Se abre una ventana con el video, el
esqueleto, la probabilidad de caída y el estado del agente.

> En caso de un fallo al momento de ejecutar python -m src.app debes DESACTIVAR "Contol Inteligente de Aplicaciones"
> esto bloquea la libreria pandas, ve a "Seguridad de Windows" -> "Control de Aplicaciones y Navegador" -> 
> "Configuración de Contol Inteligente de Aplicaciones" le das a "Desactivar"
> para activarlo de nuevo se debe REINSTALAR Widows, es un paso sin retorno.

> En caso de que sigua fallando al momento de ejecutar python -m src.app debes verificar que el proyecto 
> NO este en una carpeta con tildes u otros caracteres especiales

| Tecla | Acción |
| --- | --- |
| **P** | Simula una detección: sirve para probar la voz y Telegram sin caerse |
| **C** o botón **ESTOY BIEN** | Cancela la verificación |
| **Q** | Salir |

**Qué pasa ante una posible caída:** primero espera 1 segundo y mira la postura (estado CONFIRMANDO). Si el
torso sigue erguido, por ejemplo porque la persona se sentó, descarta la alarma sin preguntar. Si quedó
inclinada o salió del cuadro, pregunta hasta 3 veces por el altavoz si la persona está bien. Cada pregunta
termina con una **palabra al azar** (por ejemplo «naranja»), que también aparece en la pantalla: para cancelar
hay que decir esa palabra (o pulsar el botón o la tecla C). Así la televisión no puede cancelar una caída real.
«Ayuda», «no me siento bien» o «me caí» envían la alerta de inmediato.
Si dice la palabra pedida (o se pulsa el botón), vuelve a monitorear. Si dice «ayuda» o no responde, envía al
cuidador un mensaje por Telegram con un clip de unos 12 segundos y espera 60 segundos antes de volver a vigilar.
Cada alerta queda registrada en `temp/alertas.log` y los clips en `temp/clips/`.

**Antes de entrenar** no existe `models/modelo_caidas.joblib`, así que el detector usa la regla fija
(línea base). Sirve para probar todo el flujo, pero detecta peor que un modelo entrenado.

Opciones útiles:

```powershell
python -m src.app --camara 2          # usar otra cámara
python -m src.app --sin-telegram      # no enviar alertas, solo guardar el clip
python -m src.app --sin-microfono     # cancelar solo con el botón o la tecla C
python -m src.app --umbral 0.6        # cambiar el umbral de P(caída) sin reentrenar
```

---

## 5. Entrenar el modelo

El entrenamiento sigue lo visto en el curso: variables por ventana (Semana 4), modelos clásicos (Semana 5) y
evaluación por persona con línea base y umbral por costo (Semana 6).

### 5.1 Grabar los videos

Ponga el celular en un soporte, a la altura y el ángulo que tendrá en la demo, y grabe con:

```powershell
python scripts/grabar_video.py --persona ana --actividad caida
python scripts/grabar_video.py --persona ana --actividad sentarse
```

Mientras graba, el que maneja el teclado marca cada caída:

| Tecla | Marca |
| --- | --- |
| **I** | Inicio de la caída (cuando la persona empieza a caer) |
| **F** | Fin de la caída (cuando ya está en el suelo) |
| **Q** | Terminar la grabación |

El video queda en `data/raw/videos/` y sus marcas se agregan a `data/etiquetas.csv`. En los videos sin caída
no se marca nada.

**Recomendaciones para los datos:**

- Caídas **simuladas sobre colchoneta**, con cuidado. Nadie debe hacerse daño por el proyecto.
- Todos los integrantes graban y son grabados: el modelo se valida **por persona**.
- Por cada persona: unas 8–10 caídas (hacia adelante, de lado, hacia atrás, desde una silla) y la misma
  cantidad de actividades que se parecen a una caída (sentarse rápido, acostarse, agacharse, recoger algo del
  suelo, hacer ejercicio en el piso).
- Algunos videos largos (2–5 minutos) de actividad normal, para medir las falsas alarmas por hora.
- Reserve **una o dos personas** para la prueba final con `--prueba`. Esos videos no se usan para entrenar.
- Los videos pesan mucho y no se suben a GitHub. Compártanlos por Drive; lo que sí se sube es
  `data/etiquetas.csv`. Ver el formato en `data/etiquetas.ejemplo.csv`.

Para agregar videos de datasets públicos (UR Fall Detection, por ejemplo), cópielos en `data/raw/videos/` y
escriba sus filas a mano en `data/etiquetas.csv`, con el segundo de inicio y de fin de cada caída.

### 5.2 Entrenar

```powershell
python scripts/extraer_esqueletos.py              # 1. esqueletos de cada video (el paso más lento)
python scripts/construir_dataset.py               # 2. tabla de ventanas con sus variables
python scripts/entrenar.py --curva-aprendizaje    # 3. compara modelos y guarda el mejor
```

`entrenar.py` muestra una tabla como esta y guarda el mejor modelo en `models/modelo_caidas.joblib`:

```
             modelo      recall   precisión          F2   AP umbral falsas alarmas/h
  Clase mayoritaria 0.00 ± 0.00 0.00 ± 0.00 0.00 ± 0.00 0.03   0.50              0.0
         Regla fija ...
Regresión logística ...
  Árbol de decisión ...
      Random forest ...
  Gradient boosting ...
```

En `reports/` quedan la tabla completa, las curvas precisión-recall, la importancia de cada variable y la curva
de aprendizaje. Son las gráficas para el informe y la sustentación.

La próxima vez que ejecute `python -m src.app` se usará el modelo entrenado automáticamente.

### 5.3 Prueba final (una sola vez)

```powershell
python scripts/evaluar_prueba.py
```

Mide el modelo elegido y la regla fija con las personas reservadas. Hágalo **una sola vez, al final**: si después
de ver estos números cambia el modelo, la prueba deja de ser prueba.

### 5.4 Si cambian los datos o los parámetros

- Videos nuevos: repita 5.2 (`extraer_esqueletos.py` solo procesa los videos nuevos).
- Si cambia `VENTANA_S` o `POST_S` en `.env`: repita `construir_dataset.py` y `entrenar.py`.
- Si cambia una variable en `src/ml/variables.py`: repita `construir_dataset.py` y `entrenar.py`.

---

## 6. Pruebas automáticas

```powershell
python -m pytest tests
```

Prueban las variables, las etiquetas, las métricas y la interpretación de las respuestas con esqueletos
sintéticos, sin cámara.

## 7. Problemas frecuentes

| Problema | Qué revisar |
| --- | --- |
| «No se pudo abrir la cámara» | El cliente de DroidCam debe estar abierto y en Start. Revise `CAMARA_INDICE` con `listar_camaras.py`. |
| La imagen se congela | Cable flojo o el celular bloqueó la app; desactive el ahorro de batería para DroidCam. |
| `pip install` falla en PyAudio | Use Python 3.11 o 3.12 de 64 bits y actualice pip. |
| No entiende «estoy bien» | Hable cerca del micrófono; el reconocimiento necesita internet. Siempre queda el botón o la tecla C. |
| No llega la alerta | Corra `probar_telegram.py`. El cuidador debe haberle escrito `/start` al bot. |
| Demasiadas falsas alarmas | Suba el umbral con `--umbral 0.4` (mire la barra P(caída) al sentarse) o suba `ANGULO_SUELO` en `.env`. A largo plazo: grabe actividades parecidas a una caída y reentrene. |
| No detecta caídas | Revise que la persona salga completa en el video y que haya buena luz. |

## 8. Uso de herramientas de IA

Parte de este código se escribió con ayuda de Claude (Anthropic). Según las reglas del curso, hay que
declararlo en el informe: dónde y para qué se usó. Cada integrante debe poder explicar cualquier parte.
