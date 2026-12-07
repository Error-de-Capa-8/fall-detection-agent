# Entrenar con videos largos etiquetados por OmniFall

Esta guía entrena un **segundo modelo** con datos de otra fuente: videos largos y continuos de
datasets públicos, con las etiquetas de [OmniFall](https://huggingface.co/datasets/simplexsigil2/omnifall),
que dicen qué pasa en cada segundo (caminar, caer, en el suelo, sentarse, acostarse, levantarse...) y
quién aparece en cada video.

No reemplaza el modelo del equipo: con `EXPERIMENTO=omnifall`, las etiquetas, la tabla de ventanas, el
modelo y los reportes van a archivos propios (`etiquetas_omnifall.csv`, `ventanas_omnifall.csv`,
`modelo_caidas_omnifall.joblib`, `reports/omnifall/`).

## Por qué otra fuente

El modelo del equipo se entrenó con clips de menos de 2,5 s (Le2i, CAUCAFall y GMDCSA-24 recortados),
donde la caída queda al final del clip. Por eso casi no aprendió qué pasa **después** de caer (quedarse
en el suelo) y confunde sentarse rápido con caer. Los datasets de esta guía son videos continuos con
actividades que se confunden con una caída:

| Dataset | Videos | Horas | Personas | Qué tiene |
| --- | --- | --- | --- | --- |
| UP-Fall (México) | 1.118 (2 cámaras) | 9,3 | 17 | 5 tipos de caída y 6 actividades: caminar, estar de pie, sentarse, acostarse, recoger algo, saltar |
| Multiple Cameras Fall (Montreal) | 192 (24 escenas × 8 cámaras) | 2,3 | 1 actor | Caídas y actividades parecidas (sentarse en el sofá, acostarse) |

Ninguno de los dos está en los clips del equipo, así que no hay riesgo de repetir personas.

## 1. Espacio en disco

Revise cuánto espacio libre hay: `df -h ~` (Linux) o el Explorador de archivos (Windows). UP-Fall son
imágenes y ocupa bastante; si hay poco espacio, descargue solo la **cámara 1** y algunos sujetos.

**Con poco espacio, por partes.** Después de extraer los esqueletos, los videos ya no hacen falta (un
esqueleto pesa unos cientos de KB). Se puede repetir este ciclo:

1. Descargar una parte (por ejemplo Multiple Cameras Fall, o 3 sujetos de UP-Fall).
2. Correr `importar_omnifall.py` (paso 4).
3. Borrar los videos o zips de esa parte y descargar la siguiente.

El script recuerda lo ya extraído: las etiquetas incluyen todo lo extraído aunque sus videos ya no estén.

## 2. Descargar los videos

Todo va dentro de `data/omnifall/videos/`, una carpeta por dataset. La carpeta `data/omnifall/` está en
`.gitignore`: no se sube a GitHub.

### Multiple Cameras Fall

1. Abra <http://www.iro.umontreal.ca/~labimage/Dataset/> en el navegador y descargue el dataset (un zip).
2. Descomprímalo en `data/omnifall/videos/mcfd/`. Deben quedar carpetas `chute01` ... `chute24`, cada una con
   `cam1.avi` ... `cam8.avi` (no importa si quedan dentro de otra carpeta, por ejemplo `mcfd/dataset/chute01/`).

### UP-Fall

1. Abra <https://sites.google.com/up.edu.mx/har-up/> y vaya a la sección de descargas.
2. Las cámaras vienen como **un zip de imágenes por intento**, por ejemplo
   `Subject1Activity1Trial1Camera1.zip`. Use los enlaces de «Complete Downloads» si quiere todo de una vez.
3. Ponga los zips (sin descomprimir) en `data/omnifall/videos/up_fall/`. Si la descarga trae un zip por
   sujeto que contiene los zips de cada intento, descomprima solo ese zip exterior.
4. Para empezar basta con la **cámara 1**.

## 3. Revisar que se encontraron los videos

```bash
python scripts/importar_omnifall.py --datasets mcfd up_fall --camaras 1 --solo-revisar
```

Descarga las etiquetas de OmniFall (unos MB) y dice, por dataset, cuántos videos encontró y cuántos
faltan. Si dice que faltan todos, revise que la carpeta sea la correcta.

## 4. Extraer los esqueletos

Primero una prueba con pocos videos:

```bash
python scripts/importar_omnifall.py --datasets mcfd up_fall --camaras 1 --limite 10
```

Si funciona, todo (es el paso lento; si se interrumpe, al volver a correrlo sigue donde iba):

```bash
python scripts/importar_omnifall.py --datasets mcfd up_fall --camaras 1 --procesos 4
```

El resultado es `data/etiquetas_omnifall.csv`:

- **Caída** = los tramos que OmniFall marca como «fall».
- Sentarse, acostarse, levantarse, caminar... = **actividad normal**. Son justo los ejemplos difíciles.
- **Persona** = dataset + sujeto real (por ejemplo `up_fall_s3`), para validar por persona de verdad.
- **Prueba** = los sujetos de prueba oficiales de OmniFall (cross-subject). Multiple Cameras Fall tiene un
  solo actor y queda todo en entrenamiento.

## 5. Entrenar y probar

```bash
EXPERIMENTO=omnifall python scripts/construir_dataset.py
EXPERIMENTO=omnifall python scripts/entrenar.py --curva-aprendizaje
EXPERIMENTO=omnifall python scripts/generar_reporte_html.py --abrir
EXPERIMENTO=omnifall python -m src.app        # probar en vivo con este modelo
```

En Windows (PowerShell), en vez de `EXPERIMENTO=omnifall python ...`:

```powershell
$env:EXPERIMENTO = "omnifall"; python scripts/construir_dataset.py
```

Sin `EXPERIMENTO`, todo vuelve a usar el modelo del equipo.

## 5b. Agregar videos propios a la prueba

La mejor prueba es el cuarto de la demo. Los videos propios se graban con `grabar_video.py` y quedan en
`data/etiquetas_omnifall.csv` junto a los de OmniFall (`importar_omnifall.py` los conserva).

**Cómo grabar:** celular en el soporte, a la altura y el ángulo de la demo, la persona completa en el
cuadro y buena luz. Caídas **sobre colchoneta**, con alguien cuidando. Cada integrante usa siempre el
mismo nombre en `--persona` (texto, no números).

```bash
EXPERIMENTO=omnifall python scripts/grabar_video.py --persona ana --actividad caidas --prueba
EXPERIMENTO=omnifall python scripts/grabar_video.py --persona ana --actividad normal --prueba
```

Mientras graba, otra persona marca **I** cuando empieza la caída y **F** cuando ya está en el suelo; **Q** termina.

Por persona:

- 1 o 2 videos de **actividad normal** de 3 a 5 minutos: caminar, sentarse y pararse muchas veces (lento y
  rápido), acostarse en la cama, agacharse, recoger cosas. Sin marcas.
- **8 a 10 caídas** (adelante, de lado, hacia atrás, desde una silla), quedándose 3 a 5 s en el suelo. Pueden
  ir varias en un mismo video, cada una con su I y su F.

Después:

```bash
EXPERIMENTO=omnifall python scripts/extraer_esqueletos.py
EXPERIMENTO=omnifall python scripts/construir_dataset.py
```

Con `--prueba` los videos nunca se usan para entrenar ni para elegir el modelo: solo cuentan en
`evaluar_prueba.py`, que muestra los resultados por persona (sujetos de UP-Fall contra el cuarto de la demo).

## 6. Comparar con el modelo del equipo

| Pregunta | Dónde mirarlo |
| --- | --- |
| ¿Qué modelo gana en validación por persona? | `reports/validacion_modelos.csv` contra `reports/omnifall/validacion_modelos.csv` |
| ¿Pesa más la quietud al final (`movimiento_final`)? | `importancia_variables.csv` de cada uno |
| ¿Alarma al sentarse? | En vivo: siéntese 10 veces con cada modelo y cuente |
| ¿Detecta caídas sobre colchoneta? | En vivo: 10 caídas con cada modelo |

La prueba final (`evaluar_prueba.py`) se corre **una sola vez** por modelo, al final.

## Citas

- OmniFall: etiquetas y divisiones bajo CC BY-NC-SA 4.0 (uso no comercial). Ver la página del dataset.
- UP-Fall: L. Martínez-Villaseñor et al., «UP-Fall Detection Dataset: A Multimodal Approach», *Sensors*
  19(9):1988, 2019. doi:10.3390/s19091988
- Multiple Cameras Fall: E. Auvinet, C. Rougier, J. Meunier, A. St-Arnaud, J. Rousseau, «Multiple cameras
  fall dataset», Technical report 1350, DIRO, Université de Montréal, 2010.
