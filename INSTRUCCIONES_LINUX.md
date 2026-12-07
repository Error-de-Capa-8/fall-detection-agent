# Instrucciones para Linux

Guía para instalar y ejecutar el detector en **Ubuntu o Debian** (otras distribuciones: cambie `apt` por su
gestor de paquetes). Los comandos se escriben en una terminal, dentro de la carpeta del repositorio.

Esta guía solo cubre lo que cambia respecto a Windows. Para crear el bot de Telegram, grabar videos, entrenar y
usar el detector, siga [INSTRUCCIONES.md](INSTRUCCIONES.md) desde la sección 3.2, cambiando:

| En Windows (PowerShell) | En Linux (terminal) |
| --- | --- |
| `.\.venv\Scripts\Activate.ps1` | `source .venv/bin/activate` |
| `copy .env.ejemplo .env` | `cp .env.ejemplo .env` |
| Micrófono predeterminado en Configuración de Windows | Micrófono predeterminado en Configuración → Sonido |

---

## 1. En el celular

Igual que en Windows: instale **DroidCam** desde Google Play y active la **depuración USB**
(ver [INSTRUCCIONES.md, sección 1](INSTRUCCIONES.md#1-en-el-celular)).

## 2. Paquetes del sistema

```bash
sudo apt update
sudo apt install git adb portaudio19-dev alsa-utils pulseaudio-utils v4l-utils libgl1
```

| Paquete | Para qué |
| --- | --- |
| `git` | Descargar el código |
| `adb` | Conexión USB con el celular (DroidCam la usa). En versiones antiguas de Ubuntu se llama `android-tools-adb` |
| `portaudio19-dev` | Necesario para instalar PyAudio (micrófono) |
| `alsa-utils`, `pulseaudio-utils` | Reproducir los audios de las preguntas (`aplay`, `paplay`). Si el escritorio usa PipeWire, `pw-play` ya viene instalado |
| `v4l-utils` | Ver las cámaras con `v4l2-ctl --list-devices` (opcional, sirve para revisar) |
| `libgl1` | Lo necesita OpenCV; en Ubuntu de escritorio ya viene |

## 3. Python 3.12

MediaPipe todavía no funciona con las versiones más nuevas de Python. Revise cuál tiene:

```bash
python3 --version
```

**Si dice 3.11 o 3.12** (por ejemplo Ubuntu 24.04):

```bash
sudo apt install python3-venv python3-dev
python3 -m venv .venv
```

**Si dice 3.13 o más** (por ejemplo Ubuntu 25.10 o 26.04), instale Python 3.12 aparte con `uv`, sin tocar el
Python del sistema:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh      # instala uv; cierre y vuelva a abrir la terminal
uv venv --python 3.12 --seed .venv                    # descarga Python 3.12 y crea el entorno con pip
```

En los dos casos, después:

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Cada vez que abra una terminal nueva, active el entorno con `source .venv/bin/activate`.

## 4. DroidCam en Linux

1. Descargue el cliente de Linux desde <https://www.dev47apps.com/droidcam/linux/> y siga las instrucciones de esa
   página.
2. **Cree la cámara virtual.** DroidCam necesita el módulo del kernel **v4l2loopback**, que crea un dispositivo
   `/dev/videoN` donde el cliente pone la imagen del celular. Sin él, el cliente se conecta pero ningún programa ve
   la cámara. En kernels nuevos lo más confiable es el paquete de Ubuntu:

   ```bash
   sudo apt install v4l2loopback-dkms linux-headers-$(uname -r)
   sudo modprobe v4l2loopback exclusive_caps=1 card_label="DroidCam"
   v4l2-ctl --list-devices      # debe aparecer «DroidCam» con un /dev/videoN
   ```

   Para que se cargue solo en cada reinicio:

   ```bash
   echo v4l2loopback | sudo tee /etc/modules-load.d/v4l2loopback.conf
   echo 'options v4l2loopback exclusive_caps=1 card_label="DroidCam"' | sudo tee /etc/modprobe.d/v4l2loopback.conf
   ```
3. Conecte el celular por USB, acepte **«¿Permitir depuración USB?»** en el celular y abra la app DroidCam.
   `adb devices` debe mostrar el celular como `device`.
4. Abra el cliente en el computador, elija **USB** y pulse **Connect**. Déjelo abierto mientras use el detector.
5. Revise que la cámara aparece:

   ```bash
   python scripts/listar_camaras.py
   ```

   Los avisos `can't open camera by index` son normales: el script prueba índices que no son cámaras.
   La cámara nueva (por ejemplo `Cámara 2: 1280x720`) es el celular; la 0 suele ser la del portátil.
   Escriba el índice del celular en `.env` como `CAMARA_INDICE=<índice>`. Puede cambiar después de reiniciar.

## 4b. Elegir el micrófono

En Linux los números de los micrófonos cambian al conectar dispositivos, y algunos micrófonos de portátil tienen
mucho ruido de fondo. Para elegir el que mejor oye la voz:

```bash
python scripts/probar_microfono.py
```

Por cada micrófono graba 2 s de silencio y luego 3 s mientras usted dice «estoy bien», y muestra cuánto sobresale
la voz sobre el ruido. Al final sugiere una línea para `.env`. Se puede poner el **nombre** (o una parte) en vez del
número, porque el nombre no cambia:

```
MICROFONO_INDICE=Mic1
```

Luego compruebe con `python scripts/probar_voz.py`: diga la palabra que pide (por ejemplo «naranja»); debe
terminar con `→ interpretación: bien`.

> **Alternativa sin DroidCam:** `scrcpy` 2.2 o más reciente puede enviar la cámara del celular a una cámara virtual
> (`scrcpy --video-source=camera --v4l2-sink=/dev/videoN`). También necesita v4l2loopback.

## 5. Probar y ejecutar

```bash
cp .env.ejemplo .env                 # luego complete el token y el chat de Telegram (INSTRUCCIONES.md 3.3)
python scripts/probar_telegram.py
python scripts/probar_voz.py         # genera los audios, reproduce una pregunta y escucha el micrófono
python -m pytest tests               # pruebas automáticas, no necesitan cámara
python -m src.app                    # el detector
```

Las teclas y opciones del detector son las mismas de [INSTRUCCIONES.md, sección 4](INSTRUCCIONES.md#4-ejecutar-el-detector).

Para entrenar no hace falta cámara: basta con el entorno de Python y los videos
([INSTRUCCIONES.md, sección 5](INSTRUCCIONES.md#5-entrenar-el-modelo)).

## 6. Problemas frecuentes en Linux

| Problema | Qué revisar |
| --- | --- |
| `pip install` falla en PyAudio | Falta `portaudio19-dev`, o el entorno no es Python 3.11/3.12 (`python --version` con el entorno activado) |
| `pip install` no encuentra `mediapipe` | El entorno usa Python 3.13 o más. Rehaga el entorno con la sección 3 |
| «No se pudo abrir la cámara» | El cliente de DroidCam debe estar conectado. Revise el índice con `listar_camaras.py` o `v4l2-ctl --list-devices` |
| `Permission denied` al abrir `/dev/video…` | Agregue su usuario al grupo video: `sudo usermod -aG video $USER`, y cierre e inicie sesión |
| El módulo v4l2loopback no carga | Con **Secure Boot** activo, el kernel rechaza módulos sin firmar. Siga el aviso de registro de clave (MOK) que aparece al instalarlo, o desactive Secure Boot |
| `listar_camaras.py` solo muestra la cámara 0 | Falta la cámara virtual: cargue v4l2loopback (sección 4, paso 2) y vuelva a conectar el cliente de DroidCam |
| `modprobe: FATAL: Module v4l2loopback_dc not found` | Es el módulo propio de DroidCam; use el de Ubuntu (`v4l2loopback`, sección 4) |
| No se oyen las preguntas | Pruebe `paplay temp/voz/pregunta_1.wav`. Revise la salida de audio en Configuración → Sonido |
| «No se escuchó nada» en `probar_voz.py` | Elija el micrófono con `probar_microfono.py` (sección 4b). Si la voz sobresale menos de x3, baje el volumen de entrada en Configuración → Sonido |
| `Device index out of range` | El número del micrófono cambió: ponga su nombre en `MICROFONO_INDICE` (sección 4b) |
| `ImportError: libGL.so.1` | `sudo apt install libgl1` |
