"""Generación determinista de fuente reproducible a partir de metadatos validados."""

from __future__ import annotations

import hashlib
import pprint
from typing import Any

import joblib

_CLASES_PERMITIDAS = {
    "LinearRegression",
    "LogisticRegression",
    "DecisionTreeClassifier",
    "DecisionTreeRegressor",
    "RandomForestClassifier",
    "RandomForestRegressor",
    "GradientBoostingClassifier",
    "GradientBoostingRegressor",
    "KNeighborsClassifier",
    "KNeighborsRegressor",
    "MLPClassifier",
    "MLPRegressor",
    "Ridge",
    "Lasso",
    "ExtraTreesClassifier",
    "ExtraTreesRegressor",
}


def crear_codigo_reproducible(reporte: dict[str, Any], nombre_csv: str) -> str:
    """Crea un script autónomo que repite separación, selección CV y evaluación holdout."""
    objetivo = reporte.get("objetivo") or {}
    preparacion = reporte.get("preprocesamiento") or {}
    seleccion = reporte.get("modelo_seleccionado") or {}
    experimentos = [item for item in reporte.get("experimentos", []) if item.get("estado") == "completado"]
    if not objetivo.get("columna_objetivo") or not seleccion.get("clase_estimador") or not experimentos:
        raise ValueError("No hay metadatos suficientes para crear el script de reproducción.")
    if any(item.get("clase_estimador") not in _CLASES_PERMITIDAS for item in experimentos):
        raise ValueError("Un candidato no pertenece a la lista segura de estimadores reproducibles.")
    configuracion = reporte.get("configuracion_experimento") or {}
    metadata: dict[str, Any] = {
        "dataset_sha256": reporte.get("identificador_dataset_sha256"),
        "nombre_csv": nombre_csv,
        "columna_objetivo": objetivo["columna_objetivo"],
        "tipo_problema": objetivo["tipo_confirmado"],
        "semilla": configuracion["semilla"],
        "limite_hilos_numericos": configuracion.get("limite_hilos_numericos", 1),
        "particion": configuracion.get("particion"),
        "columna_grupo_excluida": preparacion.get("columna_grupo_excluida"),
        "columnas_excluidas": sorted(
            set(preparacion.get("columnas_fuga_excluidas_en_train", []))
            | set(preparacion.get("columnas_constantes_excluidas", []))
            | set(preparacion.get("columnas_identificadoras_excluidas", []))
        ),
        "predictores_numericos": preparacion.get("predictores_numericos", []),
        "predictores_categoricos": preparacion.get("predictores_categoricos", []),
        "candidatos": [
            {
                "nombre": item["modelo"],
                "clase": item["clase_estimador"],
                "parametros": item["parametros"],
            }
            for item in experimentos
        ],
    }
    literal = pprint.pformat(metadata, sort_dicts=True, width=110, compact=False)
    plantilla = '''"""Reproduce sin acceso de red el ajuste y las métricas del experimento NEXUS."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import threadpoolctl
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    auc,
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    precision_recall_curve,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from threadpoolctl import threadpool_limits

METADATOS: dict[str, Any] = __METADATOS__
ESTIMADORES: dict[str, Any] = {
    "LinearRegression": LinearRegression,
    "LogisticRegression": LogisticRegression,
    "DecisionTreeClassifier": DecisionTreeClassifier,
    "DecisionTreeRegressor": DecisionTreeRegressor,
    "RandomForestClassifier": RandomForestClassifier,
    "RandomForestRegressor": RandomForestRegressor,
    "GradientBoostingClassifier": GradientBoostingClassifier,
    "GradientBoostingRegressor": GradientBoostingRegressor,
    "KNeighborsClassifier": KNeighborsClassifier,
    "KNeighborsRegressor": KNeighborsRegressor,
    "MLPClassifier": MLPClassifier,
    "MLPRegressor": MLPRegressor,
    "Ridge": Ridge,
    "Lasso": Lasso,
    "ExtraTreesClassifier": ExtraTreesClassifier,
    "ExtraTreesRegressor": ExtraTreesRegressor,
}


def _pipeline(clase: str, parametros: dict[str, Any]) -> Pipeline:
    estimador = ESTIMADORES[clase](**parametros)
    transformadores: list[tuple[str, Pipeline, list[str]]] = []
    if METADATOS["predictores_numericos"]:
        transformadores.append(("numericas", Pipeline([
            ("imputador", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("escalador", MinMaxScaler(clip=True)),
        ]), METADATOS["predictores_numericos"]))
    if METADATOS["predictores_categoricos"]:
        transformadores.append(("categoricas", Pipeline([
            ("imputador", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            ("codificador", OneHotEncoder(handle_unknown="ignore", max_categories=30)),
        ]), METADATOS["predictores_categoricos"]))
    transformador = ColumnTransformer(transformadores, remainder="drop", sparse_threshold=0.3)
    return Pipeline([("preprocesamiento", transformador), ("estimador", estimador)])


def main() -> None:
    """Verifica el CSV, repite CV y holdout y emite métricas JSON."""
    raices = [padre for padre in Path(__file__).resolve().parents if (padre / ".nexus_ml_lab").is_dir()]
    if not raices:
        raise ValueError("No se encontró la raíz NEXUS con su directorio local de experimentos.")
    raiz = raices[0]
    parser = argparse.ArgumentParser(description="Reproduce el experimento NEXUS ML LAB")
    parser.add_argument("--csv", type=Path, default=raiz / METADATOS["nombre_csv"])
    argumentos = parser.parse_args()
    propuesta = argumentos.csv if argumentos.csv.is_absolute() else raiz / argumentos.csv
    ruta = propuesta.resolve(strict=True)
    try:
        ruta.relative_to(raiz)
    except ValueError as error:
        raise PermissionError("El CSV debe permanecer dentro del proyecto de reproducción.") from error
    if not ruta.is_file():
        raise ValueError("La ruta del CSV no es un archivo regular.")
    huella = hashlib.sha256(ruta.read_bytes()).hexdigest()
    if huella != METADATOS["dataset_sha256"]:
        raise ValueError("La huella del CSV no coincide con el dataset original.")
    datos = pd.read_csv(ruta)
    datos = datos.drop_duplicates(keep="first").copy()
    objetivo = METADATOS["columna_objetivo"]
    grupo = METADATOS["columna_grupo_excluida"]
    datos = datos.loc[datos[objetivo].notna()].copy()
    y = datos[objetivo].copy()
    columnas_x = [str(columna) for columna in datos.columns if columna not in {objetivo, grupo}]
    x = datos[columnas_x].copy()
    numericas = METADATOS["predictores_numericos"]
    categoricas = METADATOS["predictores_categoricos"]
    for columna in numericas:
        x[columna] = pd.to_numeric(x[columna], errors="coerce").replace([np.inf, -np.inf], np.nan)
    for columna in categoricas:
        normalizada = x[columna].astype("string")
        x[columna] = normalizada.astype(object).where(normalizada.notna(), np.nan)
    if METADATOS["tipo_problema"] == "regresion":
        y = pd.to_numeric(y, errors="coerce")
        finitas = np.isfinite(y.to_numpy(dtype=float, na_value=np.nan))
        x = x.loc[finitas].copy()
        y = y.loc[finitas].copy()
    semilla = METADATOS["semilla"]
    clasificacion = METADATOS["tipo_problema"] != "regresion"
    particion = METADATOS["particion"]
    test_size = particion["test_size"]
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=particion["random_state"],
        stratify=y if particion["estratificada"] else None,
    )
    excluidas = METADATOS["columnas_excluidas"]
    x_train = x_train.drop(columns=excluidas, errors="ignore")
    x_test = x_test.drop(columns=excluidas, errors="ignore")
    if x_train.shape[1] == 0:
        raise ValueError("No quedan predictores tras aplicar las exclusiones registradas.")
    if particion["cv_splitter"] == "StratifiedKFold":
        pliegues = StratifiedKFold(
            n_splits=particion["cv_folds"], shuffle=True, random_state=particion["cv_random_state"]
        )
    else:
        pliegues = KFold(
            n_splits=particion["cv_folds"], shuffle=True, random_state=particion["cv_random_state"]
        )
    puntuacion = particion["cv_scoring"]
    comparacion: list[dict[str, Any]] = []
    with threadpool_limits(limits=1):
        for candidato in METADATOS["candidatos"]:
            modelo_cv = _pipeline(candidato["clase"], candidato["parametros"])
            valores = cross_val_score(modelo_cv, x_train, y_train, cv=pliegues, scoring=puntuacion, n_jobs=1)
            comparacion.append({
                "nombre": candidato["nombre"],
                "clase": candidato["clase"],
                "media_cv": float(np.mean(valores)),
                "desviacion_cv": float(np.std(valores)),
            })
        ganador = max(comparacion, key=lambda candidato: candidato["media_cv"])
        configuracion_ganadora = next(item for item in METADATOS["candidatos"] if item["nombre"] == ganador["nombre"])
        modelo = _pipeline(configuracion_ganadora["clase"], configuracion_ganadora["parametros"])
        modelo.fit(x_train, y_train)
        predicciones = modelo.predict(x_test)
    if clasificacion:
        metricas: dict[str, Any] = {
            "accuracy": float(accuracy_score(y_test, predicciones)),
            "precision_macro": float(precision_score(y_test, predicciones, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y_test, predicciones, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(y_test, predicciones, average="macro", zero_division=0)),
            "matriz_confusion": confusion_matrix(y_test, predicciones).tolist(),
        }
        estimador = modelo.named_steps["estimador"]
        if hasattr(estimador, "predict_proba"):
            probabilidades = np.asarray(modelo.predict_proba(x_test), dtype=float)
            clases = np.asarray(estimador.classes_)
            areas_precision_recall: list[float] = []
            for indice, clase in enumerate(clases):
                binario = y_test.to_numpy() == clase
                if not np.any(binario) or np.all(binario):
                    continue
                precision, recall, _ = precision_recall_curve(binario, probabilidades[:, indice])
                areas_precision_recall.append(float(auc(recall[::-1], precision[::-1])))
            if len(areas_precision_recall) == len(clases):
                metricas["pr_auc_macro"] = float(np.mean(areas_precision_recall))
            if len(clases) == 2:
                metricas["roc_auc"] = float(roc_auc_score(y_test, probabilidades[:, 1]))
            elif len(np.unique(y_test)) == len(clases):
                metricas["roc_auc_ovr_macro"] = float(
                    roc_auc_score(y_test, probabilidades, multi_class="ovr", average="macro", labels=clases)
                )
    else:
        mse = float(mean_squared_error(y_test, predicciones))
        metricas = {
            "mae": float(mean_absolute_error(y_test, predicciones)),
            "mse": mse,
            "rmse": float(np.sqrt(mse)),
            "r2": float(r2_score(y_test, predicciones)),
        }
    print(json.dumps({
        "dataset_sha256": huella,
        "joblib_version": joblib.__version__,
        "threadpoolctl_version": threadpoolctl.__version__,
        "modelo_seleccionado": ganador["nombre"],
        "comparacion_cv": comparacion,
        "metricas_holdout": metricas,
        "filas_entrenamiento": len(y_train),
        "filas_prueba": len(y_test),
    }, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
'''
    return plantilla.replace("__METADATOS__", literal)


def versiones_reproduccion(versiones: dict[str, str]) -> str:
    """Devuelve un manifiesto pip fijado con versiones observadas durante el experimento."""
    paquetes = {
        "numpy": versiones["numpy"],
        "pandas": versiones["pandas"],
        "scikit-learn": versiones["scikit_learn"],
        "joblib": versiones.get("joblib", joblib.__version__),
        "threadpoolctl": versiones["threadpoolctl"],
    }
    return "# Versiones registradas al entrenar el modelo\n" + "\n".join(
        f"{nombre}=={version}" for nombre, version in sorted(paquetes.items())
    )


def huella_texto(texto: str) -> str:
    """Calcula SHA-256 de la fuente reproducible."""
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()
