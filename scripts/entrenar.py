"""Paso 3 del entrenamiento: compara modelos y guarda el mejor (Semanas 5 y 6).

* Validación cruzada por persona (GroupKFold): una persona nunca está a la vez
  en entrenamiento y en validación.
* Se comparan dos líneas base (clase mayoritaria y regla fija) contra regresión
  logística, árbol de decisión, random forest y gradient boosting.
* El umbral de cada modelo se elige por costo esperado (COSTO_FN y COSTO_FP).
* Se reportan recall, precisión, F2 y precisión promedio como media ± desviación
  entre pliegues, más falsas alarmas por hora en videos sin caídas.
* Los videos marcados como "prueba" NO se usan aquí: van a evaluar_prueba.py.

Uso:
    python scripts/entrenar.py
    python scripts/entrenar.py --curva-aprendizaje
"""
import argparse
import json
from datetime import datetime

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import fbeta_score, make_scorer, precision_recall_curve  # noqa: E402
from sklearn.model_selection import GroupKFold, learning_curve  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

import _raiz  # noqa: F401,E402

from src.config import CONFIG, DIR_REPORTES, RUTA_MODELO, RUTA_VENTANAS  # noqa: E402
from src.ml.evaluacion import falsas_alarmas_por_hora, metricas, umbral_por_costo  # noqa: E402
from src.ml.linea_base import LineaBaseHeuristica  # noqa: E402
from src.ml.variables import NOMBRES_VARIABLES  # noqa: E402

LINEAS_BASE = {"Clase mayoritaria", "Regla fija"}


def candidatos(semilla: int) -> dict:
    return {
        "Clase mayoritaria": DummyClassifier(strategy="most_frequent"),
        "Regla fija": LineaBaseHeuristica(),
        "Regresión logística": Pipeline([
            ("escalar", StandardScaler()),
            ("modelo", LogisticRegression(class_weight="balanced", max_iter=2000)),
        ]),
        "Árbol de decisión": Pipeline([
            ("escalar", StandardScaler()),
            ("modelo", DecisionTreeClassifier(max_depth=4, class_weight="balanced", random_state=semilla)),
        ]),
        "Random forest": Pipeline([
            ("escalar", StandardScaler()),
            ("modelo", RandomForestClassifier(
                n_estimators=200, min_samples_leaf=2, class_weight="balanced_subsample",
                n_jobs=-1, random_state=semilla,
            )),
        ]),
        "Gradient boosting": Pipeline([
            ("escalar", StandardScaler()),
            ("modelo", HistGradientBoostingClassifier(class_weight="balanced", random_state=semilla)),
        ]),
    }


def validar(modelo, X, y, grupos, cv) -> tuple[np.ndarray, list]:
    """Probabilidades fuera de pliegue y los índices de cada pliegue."""
    oof = np.zeros(len(y))
    pliegues = []
    for entrena, valida in cv.split(X, y, grupos):
        m = clone(modelo)
        if len(np.unique(y[entrena])) < 2:  # un pliegue sin caídas: no hay nada que aprender
            oof[valida] = y[entrena].mean()
        else:
            m.fit(X.iloc[entrena], y[entrena])
            oof[valida] = m.predict_proba(X.iloc[valida])[:, 1]
        pliegues.append(valida)
    return oof, pliegues


def importancias(modelo) -> pd.Series | None:
    final = modelo.steps[-1][1] if isinstance(modelo, Pipeline) else modelo
    if hasattr(final, "feature_importances_"):
        valores = final.feature_importances_
    elif hasattr(final, "coef_"):
        valores = np.abs(final.coef_[0])
    else:
        return None
    return pd.Series(valores, index=NOMBRES_VARIABLES).sort_values(ascending=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--curva-aprendizaje", action="store_true", help="también dibuja la curva de aprendizaje")
    args = parser.parse_args()

    df = pd.read_csv(RUTA_VENTANAS, dtype={"persona": str, "video": str, "split": str})
    entrenamiento = df[df["split"] == "entrenamiento"].reset_index(drop=True)
    X = entrenamiento[NOMBRES_VARIABLES]
    y = entrenamiento["etiqueta"].to_numpy()
    grupos = entrenamiento["persona"].to_numpy()

    n_personas = len(np.unique(grupos))
    if n_personas < 2:
        raise SystemExit("Se necesitan videos de al menos 2 personas para validar por persona.")
    if y.sum() == 0:
        raise SystemExit("No hay ninguna ventana de caída en entrenamiento. Revise las etiquetas.")
    cv = GroupKFold(n_splits=min(5, n_personas))
    print(f"Entrenamiento: {len(y)} ventanas ({int(y.sum())} de caída) de {n_personas} personas, "
          f"{cv.n_splits} pliegues por persona.\n")

    filas, curvas = [], {}
    for nombre, modelo in candidatos(CONFIG.semilla).items():
        oof, pliegues = validar(modelo, X, y, grupos, cv)
        umbral = umbral_por_costo(y, oof, CONFIG.costo_falso_negativo, CONFIG.costo_falso_positivo)
        por_pliegue = pd.DataFrame([metricas(y[v], oof[v], umbral) for v in pliegues])
        fila = {"modelo": nombre, "umbral": umbral}
        for m in ["recall", "precision", "f2", "ap"]:
            fila[f"{m}_media"] = por_pliegue[m].mean()
            fila[f"{m}_desv"] = por_pliegue[m].std(ddof=0)
        fila["falsas_alarmas_hora"] = falsas_alarmas_por_hora(entrenamiento, oof, umbral, CONFIG.ventana_s)
        filas.append(fila)
        curvas[nombre] = oof

    resultados = pd.DataFrame(filas)
    DIR_REPORTES.mkdir(parents=True, exist_ok=True)
    resultados.to_csv(DIR_REPORTES / "validacion_modelos.csv", index=False)

    vista = pd.DataFrame({
        "modelo": resultados["modelo"],
        "recall": [f"{a:.2f} ± {b:.2f}" for a, b in zip(resultados["recall_media"], resultados["recall_desv"])],
        "precisión": [f"{a:.2f} ± {b:.2f}" for a, b in zip(resultados["precision_media"], resultados["precision_desv"])],
        "F2": [f"{a:.2f} ± {b:.2f}" for a, b in zip(resultados["f2_media"], resultados["f2_desv"])],
        "AP": [f"{a:.2f}" for a in resultados["ap_media"]],
        "umbral": [f"{u:.2f}" for u in resultados["umbral"]],
        "falsas alarmas/h": [f"{v:.1f}" for v in resultados["falsas_alarmas_hora"]],
    })
    print(vista.to_string(index=False))

    # Se elige el modelo con mayor F2 medio (desempate: AP). La regla fija también compite:
    # si ningún modelo le gana, eso es un hallazgo que hay que reportar.
    elegibles = resultados[resultados["modelo"] != "Clase mayoritaria"]
    mejor = elegibles.sort_values(["f2_media", "ap_media"], ascending=False).iloc[0]
    nombre = mejor["modelo"]
    print(f"\nModelo elegido: {nombre} (F2 = {mejor['f2_media']:.2f}, umbral = {mejor['umbral']:.2f})")
    if nombre in LINEAS_BASE:
        print("Ningún modelo entrenado le ganó a la regla fija: repórtelo como hallazgo y revise los datos.")

    final = clone(candidatos(CONFIG.semilla)[nombre]).fit(X, y)
    paquete = {
        "modelo": final,
        "nombre": nombre,
        "umbral": float(mejor["umbral"]),
        "variables": NOMBRES_VARIABLES,
        "ventana_s": CONFIG.ventana_s,
        "post_s": CONFIG.post_s,
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "validacion": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in mejor.items()},
    }
    RUTA_MODELO.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(paquete, RUTA_MODELO)
    (DIR_REPORTES / "modelo_elegido.json").write_text(
        json.dumps({k: v for k, v in paquete.items() if k != "modelo"}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Guardado {RUTA_MODELO}")

    imp = importancias(final)
    if imp is not None:
        imp.to_csv(DIR_REPORTES / "importancia_variables.csv", header=["importancia"])
        print("\nImportancia de las variables:\n" + imp.round(3).to_string())

    # Curvas precisión-recall de todos los modelos (fuera de pliegue)
    fig, ax = plt.subplots(figsize=(7, 5))
    for nombre_m, oof in curvas.items():
        if nombre_m == "Clase mayoritaria":
            continue
        prec, rec, _ = precision_recall_curve(y, oof)
        ax.plot(rec, prec, label=nombre_m, linewidth=2.5 if nombre_m == nombre else 1.2)
    ax.axhline(y.mean(), color="gray", linestyle="--", linewidth=1, label="Azar (proporción de caídas)")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precisión")
    ax.set_title("Curvas precisión-recall (validación por persona)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(DIR_REPORTES / "curvas_pr.png", dpi=120)
    print(f"Gráficas y tablas en {DIR_REPORTES}")

    if args.curva_aprendizaje:
        tam, ent, val = learning_curve(
            clone(candidatos(CONFIG.semilla)[nombre]), X, y, groups=grupos, cv=cv,
            scoring=make_scorer(fbeta_score, beta=2, zero_division=0),
            train_sizes=np.linspace(0.3, 1.0, 5), shuffle=True, random_state=CONFIG.semilla,
        )
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(tam, ent.mean(axis=1), "o-", label="Entrenamiento")
        ax.plot(tam, val.mean(axis=1), "o-", label="Validación")
        ax.fill_between(tam, val.mean(1) - val.std(1), val.mean(1) + val.std(1), alpha=0.2)
        ax.set_xlabel("Ventanas de entrenamiento")
        ax.set_ylabel("F2 (umbral 0,5)")
        ax.set_title(f"Curva de aprendizaje · {nombre}")
        ax.legend()
        fig.tight_layout()
        fig.savefig(DIR_REPORTES / "curva_aprendizaje.png", dpi=120)
        print("Curva de aprendizaje guardada.")


if __name__ == "__main__":
    main()
