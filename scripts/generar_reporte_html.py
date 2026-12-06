"""Genera reports/reporte_modelos.html: gráficas para explicar por qué se eligió el modelo.

Lee los archivos que dejan entrenar.py y evaluar_prueba.py en reports/ y arma una
sola página HTML, sin internet ni librerías extra, lista para abrir en el navegador
o para tomar capturas para la presentación:

    reports/validacion_modelos.csv      comparación de los 6 modelos (obligatorio)
    reports/modelo_elegido.json         modelo ganador y su umbral
    reports/importancia_variables.csv   peso de cada variable en el modelo elegido
    reports/prueba_final.json           prueba final (si ya se corrió evaluar_prueba.py)
    reports/curvas_pr.png, curva_aprendizaje.png   se insertan tal cual
    data/processed/ventanas.csv         cuántas ventanas hay de cada clase

Los archivos que falten simplemente no aparecen. No modifica ningún otro archivo.

Uso:
    python scripts/entrenar.py --curva-aprendizaje
    python scripts/evaluar_prueba.py              # opcional, una sola vez
    python scripts/generar_reporte_html.py        # crea reports/reporte_modelos.html
    python scripts/generar_reporte_html.py --abrir
"""
import argparse
import base64
import html
import json
import math
import webbrowser
from datetime import datetime
from pathlib import Path

import pandas as pd

import _raiz  # noqa: F401

from src.config import CONFIG, DIR_REPORTES, RUTA_VENTANAS

LINEAS_BASE = {"Clase mayoritaria", "Regla fija"}

EXPLICA_VARIABLE = {
    "vel_max_cadera": "velocidad de bajada de la cadera",
    "descenso_cadera": "cuánto bajó la cadera",
    "vel_max_cabeza": "velocidad de bajada de la cabeza",
    "angulo_torso_inicio": "inclinación del torso al inicio",
    "angulo_torso_final": "inclinación del torso al final",
    "vel_max_angulo": "velocidad de cambio de la inclinación",
    "aspecto_final": "ancho/alto del cuerpo al final",
    "cambio_aspecto": "cambio de ancho/alto",
    "movimiento_final": "movimiento al final (quietud)",
}


# ------------------------------------------------------------------ utilidades

def esc(x) -> str:
    return html.escape(str(x))


def num(x, dec: int = 2) -> str:
    """Número con coma decimal; '—' si falta."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "—"
    if math.isnan(v):
        return "—"
    return f"{v:.{dec}f}".replace(".", ",")


def valido(x) -> bool:
    try:
        return not math.isnan(float(x))
    except (TypeError, ValueError):
        return False


def leer_json(ruta: Path):
    if not ruta.exists():
        return None
    return json.loads(ruta.read_text(encoding="utf-8"))


def imagen_base64(ruta: Path) -> str | None:
    if not ruta.exists():
        return None
    return "data:image/png;base64," + base64.b64encode(ruta.read_bytes()).decode()


# ------------------------------------------------------------------ gráficas (HTML puro)

def barras(filas: list[dict], maximo: float | None = None, dec: int = 2, unidad: str = "") -> str:
    """Barras horizontales. filas: {etiqueta, valor, desv?, resaltar?, nota?}."""
    validas = [f for f in filas if valido(f["valor"])]
    if not validas:
        return '<p class="nota">Sin datos.</p>'
    tope = maximo or max(float(f["valor"]) + float(f.get("desv") or 0) for f in validas) or 1.0
    partes = []
    for f in filas:
        v = float(f["valor"]) if valido(f["valor"]) else 0.0
        ancho = max(0.0, min(100.0, 100 * v / tope))
        clase = "barra resaltada" if f.get("resaltar") else "barra"
        bigote = ""
        texto = f"{num(f['valor'], dec)}{unidad}"
        if valido(f.get("desv")) and float(f["desv"]) > 0:
            d = float(f["desv"])
            ini = max(0.0, 100 * (v - d) / tope)
            fin = min(100.0, 100 * (v + d) / tope)
            bigote = f'<span class="bigote" style="left:{ini:.1f}%;width:{fin - ini:.1f}%"></span>'
            texto += f" ± {num(d, dec)}"
        nota = f' <span class="etq-nota">{esc(f["nota"])}</span>' if f.get("nota") else ""
        partes.append(
            f'<div class="fila" title="{esc(f["etiqueta"])}: {esc(texto)}">'
            f'<span class="etq">{esc(f["etiqueta"])}{nota}</span>'
            f'<span class="pista"><span class="{clase}" style="width:{ancho:.1f}%"></span>{bigote}</span>'
            f'<span class="val">{esc(texto)}</span></div>'
        )
    return '<div class="barras">' + "".join(partes) + "</div>"


def barras_agrupadas(grupos: list[str], series: list[tuple[str, list]], maximo: float = 1.0) -> str:
    """Varias series por grupo (p. ej. recall y precisión de cada modelo)."""
    leyenda = "".join(
        f'<span class="ley"><span class="cuadro s{i + 1}"></span>{esc(n)}</span>' for i, (n, _) in enumerate(series)
    )
    filas = []
    for g, grupo in enumerate(grupos):
        sub = []
        for i, (nombre, valores) in enumerate(series):
            v = valores[g]
            ancho = 100 * float(v) / maximo if valido(v) else 0
            sub.append(
                f'<div class="fila fina" title="{esc(grupo)} · {esc(nombre)}: {num(v)}">'
                f'<span class="etq">{esc(grupo) if i == 0 else ""}</span>'
                f'<span class="pista"><span class="barra s{i + 1}" style="width:{max(0, min(100, ancho)):.1f}%"></span></span>'
                f'<span class="val">{num(v)}</span></div>'
            )
        filas.append('<div class="grupo">' + "".join(sub) + "</div>")
    return f'<div class="leyenda">{leyenda}</div><div class="barras">' + "".join(filas) + "</div>"


def barra_segmentada(partes: list[tuple[str, float, str]]) -> str:
    """Un total dividido en partes: (nombre, cantidad, clase de color)."""
    total = sum(v for _, v, _ in partes) or 1
    seg = "".join(
        f'<span class="seg {c}" style="width:{100 * v / total:.2f}%" title="{esc(n)}: {int(v)} ({100 * v / total:.1f} %)"></span>'
        for n, v, c in partes if v > 0
    )
    ley = "".join(
        f'<span class="ley"><span class="cuadro {c}"></span>{esc(n)}: <b>{int(v)}</b> ({num(100 * v / total, 1)} %)</span>'
        for n, v, c in partes
    )
    return f'<div class="segmentada">{seg}</div><div class="leyenda">{ley}</div>'


# ------------------------------------------------------------------ secciones

def seccion(titulo: str, explicacion: str, contenido: str) -> str:
    return f'<section><h2>{esc(titulo)}</h2><p class="explica">{explicacion}</p>{contenido}</section>'


def justificacion(res: pd.DataFrame, elegido: str) -> str:
    orden = res[res["modelo"] != "Clase mayoritaria"].sort_values(["f2_media", "ap_media"], ascending=False)
    gan = orden.iloc[0]
    puntos = [
        f"<li><b>{esc(elegido)}</b> obtuvo el <b>F2 medio más alto</b> ({num(gan['f2_media'])}) en la "
        "validación por persona. F2 es el criterio del proyecto porque pesa más no perder caídas (recall).</li>"
    ]
    if len(orden) > 1:
        seg = orden.iloc[1]
        dif = gan["f2_media"] - seg["f2_media"]
        texto = (f"<li>El segundo fue <b>{esc(seg['modelo'])}</b> con F2 = {num(seg['f2_media'])} "
                 f"(diferencia de {num(dif)}).")
        if valido(gan.get("f2_desv")) and dif < float(gan["f2_desv"]):
            texto += (" La diferencia es menor que la variación entre pliegues "
                      f"(± {num(gan['f2_desv'])}), así que en la práctica rinden parecido: conviene decirlo.")
        puntos.append(texto + "</li>")
    regla = res[res["modelo"] == "Regla fija"]
    if not regla.empty and elegido != "Regla fija":
        r = regla.iloc[0]
        puntos.append(
            f"<li>Frente a la <b>regla fija</b> (un «if» sin aprendizaje, F2 = {num(r['f2_media'])}), el modelo mejora "
            f"el F2 en {num(gan['f2_media'] - r['f2_media'])}: eso muestra que el aprendizaje automático aporta.</li>"
        )
    elif elegido == "Regla fija":
        puntos.append("<li><b>Ningún modelo entrenado le ganó a la regla fija.</b> Es un hallazgo que hay que "
                      "reportar y que sugiere revisar o ampliar los datos.</li>")
    may = res[res["modelo"] == "Clase mayoritaria"]
    if not may.empty:
        puntos.append(f"<li>La <b>clase mayoritaria</b> (decir siempre «no caída») tiene recall = "
                      f"{num(may.iloc[0]['recall_media'])}: por eso no se usa la exactitud para comparar.</li>")
    if valido(gan.get("falsas_alarmas_hora")):
        puntos.append(f"<li>Con su umbral ({num(gan['umbral'])}) daría unas <b>{num(gan['falsas_alarmas_hora'], 1)} "
                      "falsas alarmas por hora</b> en videos sin caídas; la verificación por voz las filtra antes "
                      "de avisar al cuidador.</li>")
    return "<ul class='puntos'>" + "".join(puntos) + "</ul>"


def generar(dir_reportes: Path, ruta_ventanas: Path) -> str:
    ruta_val = dir_reportes / "validacion_modelos.csv"
    if not ruta_val.exists():
        raise SystemExit(f"No existe {ruta_val}. Corra primero: python scripts/entrenar.py")
    res = pd.read_csv(ruta_val)
    elegido_json = leer_json(dir_reportes / "modelo_elegido.json") or {}
    if elegido_json.get("nombre"):
        elegido = elegido_json["nombre"]
    else:  # misma regla que entrenar.py
        elegido = res[res["modelo"] != "Clase mayoritaria"].sort_values(
            ["f2_media", "ap_media"], ascending=False).iloc[0]["modelo"]
    gan = res[res["modelo"] == elegido].iloc[0]
    secciones = []

    # 1. Resumen
    tarjetas = [
        ("F2 (validación)", f"{num(gan['f2_media'])} ± {num(gan['f2_desv'])}"),
        ("Recall", f"{num(gan['recall_media'])}"),
        ("Precisión", f"{num(gan['precision_media'])}"),
        ("Umbral elegido", num(gan["umbral"])),
        ("Falsas alarmas/h", num(gan["falsas_alarmas_hora"], 1)),
    ]
    tarj = "".join(f'<div class="tarjeta"><span>{esc(a)}</span><b>{esc(b)}</b></div>' for a, b in tarjetas)
    secciones.append(
        f'<section class="resumen"><p class="sobre">Modelo elegido</p><h1>{esc(elegido)}</h1>'
        f'<div class="tarjetas">{tarj}</div><h3>¿Por qué este modelo y no los otros?</h3>'
        f'{justificacion(res, elegido)}</section>'
    )

    # 2. F2
    orden = res.sort_values("f2_media", ascending=False)
    secciones.append(seccion(
        "1. F2 por modelo: el criterio de elección",
        "F2 combina precisión y recall dando más peso al recall (no perder caídas). La barra es la media en la "
        "validación cruzada por persona y la línea fina muestra ± una desviación entre pliegues: si es larga, el "
        "modelo es inestable entre personas. En azul, el modelo elegido.",
        barras([{"etiqueta": r["modelo"], "valor": r["f2_media"], "desv": r["f2_desv"],
                 "resaltar": r["modelo"] == elegido,
                 "nota": "línea base" if r["modelo"] in LINEAS_BASE else ""} for _, r in orden.iterrows()],
               maximo=1.0),
    ))

    # 3. Recall y precisión
    secciones.append(seccion(
        "2. Recall y precisión de cada modelo",
        "Recall: de todas las caídas, cuántas detecta. Precisión: de todas las alarmas, cuántas eran caídas. "
        "El proyecto prioriza el recall; una precisión baja se compensa con la verificación por voz.",
        barras_agrupadas(list(orden["modelo"]), [("Recall", list(orden["recall_media"])),
                                                 ("Precisión", list(orden["precision_media"]))]),
    ))

    # 4. AP y falsas alarmas
    secciones.append(seccion(
        "3. Precisión promedio (AP)",
        "Calidad del modelo con todos los umbrales posibles (área bajo la curva precisión-recall). Sirve para "
        "desempatar cuando dos modelos tienen F2 parecido. Más alto es mejor.",
        barras([{"etiqueta": r["modelo"], "valor": r["ap_media"], "resaltar": r["modelo"] == elegido}
                for _, r in res.sort_values("ap_media", ascending=False).iterrows()], maximo=1.0),
    ))
    fa = res[res["falsas_alarmas_hora"].apply(valido)].sort_values("falsas_alarmas_hora")
    if not fa.empty:
        secciones.append(seccion(
            "4. Falsas alarmas por hora",
            "Cuántas veces por hora el modelo daría una alarma en videos donde nadie se cae, con su umbral "
            "elegido. Más bajo es mejor. Mide cuánto molestaría el sistema en el día a día.",
            barras([{"etiqueta": r["modelo"], "valor": r["falsas_alarmas_hora"], "resaltar": r["modelo"] == elegido}
                    for _, r in fa.iterrows()], dec=1),
        ))

    # 5. Importancia
    ruta_imp = dir_reportes / "importancia_variables.csv"
    if ruta_imp.exists():
        imp = pd.read_csv(ruta_imp, index_col=0).iloc[:, 0].sort_values(ascending=False)
        secciones.append(seccion(
            f"5. Qué variables usa más el modelo ({elegido})",
            "Peso de cada una de las 9 variables cinemáticas en el modelo elegido (en árboles, su importancia; en la "
            "regresión logística, el tamaño de su coeficiente). Permite explicar en qué se fija el modelo.",
            barras([{"etiqueta": k, "valor": v, "resaltar": True, "nota": EXPLICA_VARIABLE.get(k, "")}
                    for k, v in imp.items()], dec=3),
        ))

    # 6. Prueba final
    prueba = leer_json(dir_reportes / "prueba_final.json")
    if prueba:
        nombres = list(prueba)
        metr = [("Recall", "recall"), ("Precisión", "precision"), ("F2", "f2"), ("AP", "ap")]
        series = [(n, [prueba[n].get(k) for _, k in metr]) for n in nombres]
        contenido = barras_agrupadas([m for m, _ in metr], series)
        p = prueba.get(elegido) or prueba[nombres[0]]
        if all(k in p for k in ("vp", "fn", "fp", "vn")):
            contenido += (
                f"<h3>Ventanas de prueba de {esc(elegido)}</h3>"
                "<p class='explica'>Cómo clasificó el modelo cada ventana de las personas reservadas para la prueba "
                "(matriz de confusión).</p>"
                + barra_segmentada([("Caídas detectadas (VP)", p["vp"], "s1"),
                                    ("Caídas no detectadas (FN)", p["fn"], "s2"),
                                    ("Falsas alarmas (FP)", p["fp"], "s4"),
                                    ("Normales bien clasificadas (VN)", p["vn"], "gris")])
                + f"<table class='matriz'><tr><th></th><th>Predijo caída</th><th>Predijo normal</th></tr>"
                f"<tr><th>Era caída</th><td>{int(p['vp'])}</td><td>{int(p['fn'])}</td></tr>"
                f"<tr><th>Era normal</th><td>{int(p['fp'])}</td><td>{int(p['vn'])}</td></tr></table>"
            )
        fa_p = [(n, prueba[n].get("falsas_alarmas_hora")) for n in nombres]
        if any(valido(v) for _, v in fa_p):
            contenido += "<h3>Falsas alarmas por hora en la prueba</h3>" + barras(
                [{"etiqueta": n, "valor": v, "resaltar": n == elegido} for n, v in fa_p], dec=1)
        secciones.append(seccion(
            "6. Prueba final con personas nuevas",
            "Resultado de evaluar_prueba.py: el modelo elegido frente a la regla fija, con personas o escenas que "
            "nunca se usaron para entrenar ni para elegir el modelo. Es la medida más honesta del desempeño real.",
            contenido,
        ))

    # 7. Datos
    if ruta_ventanas.exists():
        v = pd.read_csv(ruta_ventanas, usecols=lambda c: c in {"etiqueta", "split", "persona", "video"})
        partes = []
        for split in ["entrenamiento", "prueba"]:
            d = v[v["split"] == split]
            if d.empty:
                continue
            partes.append(f"<h3>{esc(split.capitalize())}: {len(d)} ventanas, {d['video'].nunique()} videos, "
                          f"{d['persona'].nunique()} personas o escenas</h3>"
                          + barra_segmentada([("Caída (1)", int((d['etiqueta'] == 1).sum()), "s1"),
                                              ("Normal (0)", int((d['etiqueta'] == 0).sum()), "gris")]))
        if partes:
            secciones.append(seccion(
                "7. Datos con los que se entrenó",
                "Cuántas ventanas de 2 s hay de cada clase. Las caídas son pocas frente a las ventanas normales: por "
                "eso la exactitud engaña y los modelos usan pesos balanceados (class_weight).",
                "".join(partes),
            ))

    # 8. Imágenes de entrenar.py
    for archivo, titulo, texto in [
        ("curvas_pr.png", "8. Curvas precisión-recall (de entrenar.py)",
         "Cada curva muestra la precisión que logra un modelo para cada nivel de recall. La que queda más arriba y "
         "a la derecha es mejor; el modelo elegido va con línea gruesa. La línea gris es el azar."),
        ("curva_aprendizaje.png", "9. Curva de aprendizaje (de entrenar.py --curva-aprendizaje)",
         "F2 en entrenamiento y validación según la cantidad de ventanas. Si las curvas siguen subiendo, más videos "
         "ayudarían; si quedan muy separadas, hay sobreajuste."),
    ]:
        img = imagen_base64(dir_reportes / archivo)
        if img:
            secciones.append(seccion(titulo, texto, f'<img class="figura" src="{img}" alt="{esc(titulo)}">'))

    # 9. Tabla completa
    cols = [("modelo", "Modelo", None), ("f2_media", "F2", 2), ("f2_desv", "± F2", 2), ("recall_media", "Recall", 2),
            ("precision_media", "Precisión", 2), ("ap_media", "AP", 2), ("umbral", "Umbral", 2),
            ("falsas_alarmas_hora", "Falsas alarmas/h", 1)]
    cab = "".join(f"<th>{t}</th>" for _, t, _ in cols)
    cuerpo = "".join(
        "<tr" + (" class='elegido'" if r["modelo"] == elegido else "") + ">"
        + "".join(f"<td>{esc(r[c]) if d is None else num(r[c], d)}</td>" for c, _, d in cols) + "</tr>"
        for _, r in orden.iterrows())
    secciones.append(seccion(
        "Tabla completa de la validación",
        "Los mismos números de reports/validacion_modelos.csv, ordenados por F2.",
        f'<div class="scroll"><table class="tabla"><tr>{cab}</tr>{cuerpo}</table></div>',
    ))

    fecha = elegido_json.get("fecha", "")
    pie = (f"Generado el {datetime.now():%Y-%m-%d %H:%M} con scripts/generar_reporte_html.py. "
           f"Modelo entrenado: {esc(fecha) or 'sin fecha'}. Costos usados para el umbral: "
           f"no detectar una caída = {num(CONFIG.costo_falso_negativo, 0)}, falsa alarma = "
           f"{num(CONFIG.costo_falso_positivo, 0)}.")
    return PLANTILLA.replace("{{CONTENIDO}}", "".join(secciones)).replace("{{PIE}}", pie)


PLANTILLA = """<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Elección del modelo de caídas</title>
<style>
:root{color-scheme:light;--fondo:#fff;--tinta:#191919;--suave:#666;--linea:#e3e3e3;--pista:#f1f1f1;
 --s1:#257de0;--s2:#f47230;--s4:#f2a600;--gris:#b9b9b9}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme=light])){color-scheme:dark;--fondo:#191919;--tinta:#efefef;
 --suave:#9c9c9c;--linea:#333;--pista:#262626;--s1:#338ced;--s2:#e76624;--s4:#d28e05;--gris:#555}}
:root[data-theme=dark]{color-scheme:dark;--fondo:#191919;--tinta:#efefef;--suave:#9c9c9c;--linea:#333;--pista:#262626;
 --s1:#338ced;--s2:#e76624;--s4:#d28e05;--gris:#555}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--fondo);color:var(--tinta);font:16px/1.55 system-ui,"Segoe UI",Roboto,Arial,sans-serif}
main{max-width:980px;margin:0 auto;padding:36px 22px 60px}
h1{font-size:2.4rem;line-height:1.1;margin:.1rem 0 1.2rem}
h2{font-size:1.35rem;margin:0 0 .3rem}
h3{font-size:1.02rem;margin:1.4rem 0 .4rem}
section{padding:28px 0;border-top:1px solid var(--linea)}
section.resumen{border-top:0;padding-top:0}
.sobre{margin:0;color:var(--suave);font-size:.95rem}
.explica,.nota{color:var(--suave);margin:.2rem 0 1rem;max-width:72ch}
.tarjetas{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}
.tarjeta{border:1px solid var(--linea);border-radius:10px;padding:12px 14px}
.tarjeta span{display:block;color:var(--suave);font-size:.85rem}.tarjeta b{font-size:1.45rem}
.puntos li{margin:.35rem 0}
.barras{display:grid;gap:8px}
.grupo{display:grid;gap:3px;padding-bottom:6px}
.fila{display:grid;grid-template-columns:minmax(120px,240px) 1fr 110px;align-items:center;gap:12px}
.etq{font-size:.95rem}.etq-nota{display:block;color:var(--suave);font-size:.8rem}
.pista{position:relative;height:20px;background:var(--pista);border-radius:0 4px 4px 0}
.fila.fina .pista{height:14px}
.barra{position:absolute;left:0;top:0;bottom:0;background:var(--gris);border-radius:0 4px 4px 0}
.barra.resaltada,.barra.s1{background:var(--s1)}.barra.s2{background:var(--s2)}.barra.s3{background:var(--s4)}
.bigote{position:absolute;top:50%;height:2px;background:var(--tinta);opacity:.55}
.bigote:before,.bigote:after{content:"";position:absolute;top:-5px;height:12px;width:2px;background:inherit}
.bigote:before{left:0}.bigote:after{right:0}
.val{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;font-size:.92rem}
.fila:hover .barra{filter:brightness(1.12)}
.leyenda{display:flex;flex-wrap:wrap;gap:6px 18px;margin:.3rem 0 .8rem;font-size:.92rem}
.ley{display:inline-flex;align-items:center;gap:6px}
.cuadro{width:12px;height:12px;border-radius:3px;background:var(--gris)}
.cuadro.s1,.seg.s1{background:var(--s1)}.cuadro.s2,.seg.s2{background:var(--s2)}.cuadro.s3{background:var(--s4)}
.cuadro.s4,.seg.s4{background:var(--s4)}.cuadro.gris,.seg.gris{background:var(--gris)}
.segmentada{display:flex;gap:2px;height:34px;border-radius:4px;overflow:hidden}
.seg{display:block;height:100%}
.figura{max-width:100%;border:1px solid var(--linea);border-radius:8px;background:#fff}
.scroll{overflow-x:auto}
table{border-collapse:collapse;font-size:.92rem}
th,td{border:1px solid var(--linea);padding:6px 10px;text-align:right}
th:first-child,td:first-child{text-align:left}
.tabla tr.elegido td{font-weight:700;background:color-mix(in srgb,var(--s1) 14%,transparent)}
.matriz{margin-top:1rem}.matriz td{min-width:110px;text-align:center;font-size:1.1rem}
footer{color:var(--suave);font-size:.85rem;border-top:1px solid var(--linea);padding-top:16px}
@media (max-width:600px){.fila{grid-template-columns:1fr 88px}.fila .etq{grid-column:1 / -1}h1{font-size:1.8rem}}
@media print{section{break-inside:avoid}}
</style></head><body><main>
{{CONTENIDO}}
<footer>{{PIE}}</footer>
</main></body></html>
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reportes", default=str(DIR_REPORTES), help="carpeta con los resultados de entrenar.py")
    parser.add_argument("--ventanas", default=str(RUTA_VENTANAS), help="tabla de ventanas (para contar las clases)")
    parser.add_argument("--abrir", action="store_true", help="abrir el reporte en el navegador al terminar")
    args = parser.parse_args()

    dir_reportes = Path(args.reportes)
    pagina = generar(dir_reportes, Path(args.ventanas))
    salida = dir_reportes / "reporte_modelos.html"
    salida.write_text(pagina, encoding="utf-8")
    print(f"Guardado {salida}")
    if args.abrir:
        webbrowser.open(salida.resolve().as_uri())


if __name__ == "__main__":
    main()
