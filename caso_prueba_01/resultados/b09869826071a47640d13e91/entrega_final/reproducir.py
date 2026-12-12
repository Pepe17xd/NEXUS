"""Reproduce sin acceso de red el ajuste y las métricas del experimento NEXUS."""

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
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from threadpoolctl import threadpool_limits

METADATOS: dict[str, Any] = {'candidatos': [{'clase': 'LinearRegression',
                 'nombre': 'Regresión lineal',
                 'parametros': {'copy_X': True,
                                'fit_intercept': True,
                                'n_jobs': None,
                                'positive': False,
                                'tol': 1e-06}},
                {'clase': 'DecisionTreeRegressor',
                 'nombre': 'Árbol de decisión',
                 'parametros': {'categorical_features': None,
                                'ccp_alpha': 0.0,
                                'criterion': 'squared_error',
                                'max_depth': 8,
                                'max_features': None,
                                'max_leaf_nodes': None,
                                'min_impurity_decrease': 0.0,
                                'min_samples_leaf': 1,
                                'min_samples_split': 2,
                                'min_weight_fraction_leaf': 0.0,
                                'monotonic_cst': None,
                                'random_state': 42,
                                'splitter': 'best'}},
                {'clase': 'RandomForestRegressor',
                 'nombre': 'Random Forest',
                 'parametros': {'bootstrap': True,
                                'categorical_features': None,
                                'ccp_alpha': 0.0,
                                'criterion': 'squared_error',
                                'max_depth': 10,
                                'max_features': 1.0,
                                'max_leaf_nodes': None,
                                'max_samples': None,
                                'min_impurity_decrease': 0.0,
                                'min_samples_leaf': 1,
                                'min_samples_split': 2,
                                'min_weight_fraction_leaf': 0.0,
                                'monotonic_cst': None,
                                'n_estimators': 80,
                                'n_jobs': 1,
                                'oob_score': False,
                                'random_state': 42,
                                'verbose': 0,
                                'warm_start': False}},
                {'clase': 'KNeighborsRegressor',
                 'nombre': 'KNN',
                 'parametros': {'algorithm': 'auto',
                                'leaf_size': 30,
                                'metric': 'minkowski',
                                'metric_params': None,
                                'n_jobs': 1,
                                'n_neighbors': 3,
                                'p': 2,
                                'weights': 'distance'}},
                {'clase': 'GradientBoostingRegressor',
                 'nombre': 'Gradient Boosting',
                 'parametros': {'alpha': 0.9,
                                'ccp_alpha': 0.0,
                                'criterion': 'deprecated',
                                'init': None,
                                'learning_rate': 0.1,
                                'loss': 'squared_error',
                                'max_depth': 2,
                                'max_features': None,
                                'max_leaf_nodes': None,
                                'min_impurity_decrease': 0.0,
                                'min_samples_leaf': 1,
                                'min_samples_split': 2,
                                'min_weight_fraction_leaf': 0.0,
                                'n_estimators': 60,
                                'n_iter_no_change': None,
                                'random_state': 42,
                                'subsample': 1.0,
                                'tol': 0.0001,
                                'validation_fraction': 0.1,
                                'verbose': 0,
                                'warm_start': False}}],
 'columna_grupo_excluida': None,
 'columna_objetivo': 'nota_final',
 'columnas_excluidas': [],
 'dataset_sha256': '6a221a46b4687a7ea3e4f99aab823d5ca43628fe72f8d61258b6c47dec734669',
 'limite_hilos_numericos': 1,
 'nombre_csv': 'estudiantes.csv',
 'particion': {'cv_folds': 3,
               'cv_random_state': 42,
               'cv_scoring': 'neg_mean_absolute_error',
               'cv_splitter': 'KFold',
               'estratificada': False,
               'random_state': 42,
               'test_size': 0.25},
 'predictores_categoricos': ['acceso_internet', 'modalidad'],
 'predictores_numericos': ['horas_estudio', 'asistencia', 'nota_previa', 'horas_sueno'],
 'semilla': 42,
 'tipo_problema': 'regresion'}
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

