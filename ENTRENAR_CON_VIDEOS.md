# Entrenar con videos ya grabados (carpeta por clase)

Esta guía es para entrenar el modelo con videos que ya existen (descargados de internet o grabados
antes), organizados en una carpeta con una subcarpeta por clase. No cambia nada del flujo original de
[INSTRUCCIONES.md](../INSTRUCCIONES.md): solo agrega tres scripts.

```
data-video/
    caida/       videos donde la persona se cae
    no caida/    videos sin caída: sentarse, acostarse, caminar...
```

La etiqueta de cada video sale del nombre de su carpeta. Se aceptan `.mp4`, `.avi`, `.mov` y `.mkv`.
Una carpeta cuyo nombre empiece por «caida» o «fall» es de caídas; cualquier otra (por ejemplo
«no caida», «sin caída» o «sentarse») es de videos sin caída.

## Pasos

Con el entorno activado (`.\.venv\Scripts\Activate.ps1`), desde la raíz del repositorio:

```powershell
python scripts/importar_carpeta.py --carpeta data-video          # 1. esqueletos, escenas y marcas automáticas
python scripts/revisar_caidas.py --carpeta data-video            # 2. (recomendado) revisar las marcas
python scripts/construir_dataset_carpeta.py                      # 3. elegir videos y armar la tabla
python scripts/entrenar.py --curva-aprendizaje                   # 4. entrenar, igual que siempre
python scripts/evaluar_prueba.py                                 # 5. prueba final, UNA sola vez
```

### 1. Importar

`importar_carpeta.py` saca el esqueleto de cada video con MediaPipe. Es el paso lento (con unos
2.300 videos cortos, del orden de media hora a una hora, según el computador). Si se interrumpe, al volver a correrlo sigue donde iba. Use `--procesos 4` para procesar más videos a la vez.

```powershell
python scripts/importar_carpeta.py --carpeta data-video --procesos 4    
# Depende de los núcleos del procesador del computador 
```

Además:

* **Clips cortos.** Un video más corto que la ventana de análisis (2 s + 0,5 s) se usa entero como
  una sola ventana, con la etiqueta de su carpeta.
* **Momento de la caída.** En los videos largos de caída, busca solo el momento en que la cabeza
  baja más rápido. Esa marca es una estimación: conviene revisarla en el paso 2.
* **Escenas.** Los nombres de los archivos no dicen quién aparece, así que agrupa los videos por
  escena (mismo fondo y misma cámara). La escena hace de «persona» en la validación: una escena nunca está a la vez en entrenamiento y en validación, para que el resultado no salga mejor de lo que es.
* **Prueba final.** Reserva escenas completas (15 % de los videos por defecto, `--prueba 0.15`) para
  `evaluar_prueba.py`.

El resultado es `data/videos_carpeta.csv`, una fila por video. Se puede abrir en Excel:

| Columna | Qué es |
| --- | --- |
| `video`, `clase`, `etiqueta` | Ruta del video, su carpeta y 1 = caída / 0 = sin caída |
| `escena` | Grupo de la validación por persona |
| `duracion_s`, `corto` | Duración y si se usa como una sola ventana |
| `deteccion_pct` | % de frames en que MediaPipe encontró a la persona |
| `caida_inicio_s`, `caida_fin_s`, `revisado` | Momento de la caída y si se revisó a mano |
| `usar` | **1 = entra al entrenamiento, 0 = no.** Cámbielo para excluir videos |
| `split` | `entrenamiento` o `prueba` |

Si se agregan videos nuevos a la carpeta, vuelva a correr el paso 1: solo procesa los nuevos y
conserva lo que se cambió a mano (`usar`, marcas revisadas y `split`).

### 2. Revisar las caídas

`revisar_caidas.py` muestra cada video largo de caída con la marca automática en una barra de tiempo.
El borde se pone rojo durante la caída marcada.

| Tecla | Acción |
| --- | --- |
| ESPACIO | Pausa / reproduce |
| A / D | Retrocede / avanza (un frame en pausa) |
| I | Inicio de la caída en el instante actual |
| F | Fin de la caída (ya en el suelo) |
| ENTER | Guarda y pasa al siguiente |
| X | Excluye el video (`usar = 0`) |
| N / B | Siguiente / anterior sin guardar |
| Q | Salir (lo guardado queda guardado) |

`--solo-dudosos` muestra solo los videos donde la marca automática es menos confiable.

### 3. Elegir los videos

`construir_dataset_carpeta.py` escribe `data/processed/ventanas.csv`, la misma tabla que usa
`entrenar.py`. Por defecto usa todos los videos con `usar = 1` y persona detectada en al menos el 50 % de los frames. Filtros que se pueden combinar:

```powershell
python scripts/construir_dataset_carpeta.py --lista mis_videos.txt        # solo los de la lista
python scripts/construir_dataset_carpeta.py --max-por-clase 300           # 300 al azar por clase
python scripts/construir_dataset_carpeta.py --clases caida "no caida"
python scripts/construir_dataset_carpeta.py --excluir-escenas escena_004 escena_010
python scripts/construir_dataset_carpeta.py --solo-largos                 # o --solo-cortos
python scripts/construir_dataset_carpeta.py --solo-revisados              # caídas largas revisadas a mano
python scripts/construir_dataset_carpeta.py --sumar-grabados              # + videos de data/etiquetas.csv
```

`mis_videos.txt` lleva un video por línea, con la ruta tal como aparece en la columna `video`
(por ejemplo `caida/1  (5).mp4`). La lista de los videos que se usaron queda en
`data/processed/seleccion_videos.csv`.

### 4 y 5. Entrenar y evaluar

Igual que en [INSTRUCCIONES.md](../INSTRUCCIONES.md), sección 5.2 y 5.3. `entrenar.py` guarda el mejor
modelo en `models/modelo_caidas.joblib` y `python -m src.app` lo usa la próxima vez.

## Para tener en cuenta

* **Falsas alarmas por hora.** Con clips de 2 segundos esta métrica sale muy alta, porque se mide
  sobre muy poco tiempo de video sin caída. Para medirla bien hacen falta videos largos (minutos) de
  actividad normal.
* **Clips cortos y la cámara en vivo.** En los clips cortos la persona cae casi al final, así que se
  ve poco de lo que pasa después (si queda quieta en el suelo). El modelo los aprende igual, pero
  conviene probar el detector en vivo con la cámara real antes de la demo.
* **Los esqueletos pesan.** `data/processed/esqueletos_carpeta/` no se sube a Git.
