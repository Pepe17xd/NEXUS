"""Baseline neuronal tabular pequeño para comprobar un flujo de Deep Learning."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ...configuracion import Configuracion
from ...datos import leer_csv_seguro
from ...modelos import EstadoResultado, Evidencia, ResultadoAgente
from ..utilidades_tabulares import MAX_FILAS_ENTRENAMIENTO, preparar_variables_numericas


def entrenar_mlp_tabular(datos: pd.DataFrame, objetivo: str) -> ResultadoAgente:
    """Ajusta una red MLP de dos capas ocultas en CPU con datos acotados."""
    x, y, clasificacion = preparar_variables_numericas(datos, objetivo)
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y if clasificacion else None,
    )
    configuracion_modelo = {
        "hidden_layer_sizes": (32, 16),
        "max_iter": 120,
        "early_stopping": False,
        "random_state": 42,
        "alpha": 0.001,
    }
    if clasificacion:
        modelo = MLPClassifier(**configuracion_modelo)
    else:
        modelo = MLPRegressor(**configuracion_modelo)
    pipeline = Pipeline(
        [
            ("imputador", SimpleImputer(strategy="median")),
            ("escalador", StandardScaler()),
            ("red", modelo),
        ]
    )
    with warnings.catch_warnings(record=True) as avisos:
        warnings.simplefilter("always", ConvergenceWarning)
        pipeline.fit(x_train, y_train if clasificacion else y_train.astype(float))
    predicciones = pipeline.predict(x_test)
    if clasificacion:
        metricas: dict[str, float | int | str | bool | None] = {
            "accuracy": float(accuracy_score(y_test, predicciones)),
            "f1_macro": float(f1_score(y_test, predicciones, average="macro", zero_division=0)),
            "tipo_problema": "clasificacion",
        }
    else:
        metricas = {
            "mae": float(mean_absolute_error(y_test.astype(float), predicciones)),
            "r2": float(r2_score(y_test.astype(float), predicciones)),
            "tipo_problema": "regresion",
        }
    if not all(np.isfinite(valor) for valor in metricas.values() if isinstance(valor, float)):
        raise ValueError("La red neuronal produjo una métrica no finita.")
    convergio = not any(issubclass(aviso.category, ConvergenceWarning) for aviso in avisos)
    nombre_modelo = "MLPClassifier" if clasificacion else "MLPRegressor"
    return ResultadoAgente(
        agente="especialista_deep_learning",
        estado=EstadoResultado.COMPLETADO,
        resumen=(
            f"{nombre_modelo} de dos capas ocultas entrenado en CPU; convergencia="
            f"{convergio}. No se persistió ningún objeto del modelo."
        ),
        evidencias=[
            Evidencia(
                fuente="experimento MLP determinista",
                extracto=(
                    f"arquitectura=(32, 16); semilla=42; iteraciones={pipeline.named_steps['red'].n_iter_}; "
                    f"train={len(x_train)}; test={len(x_test)}"
                ),
            )
        ],
        metricas={
            **metricas,
            "modelo": nombre_modelo,
            "convergio": convergio,
            "iteraciones": int(pipeline.named_steps["red"].n_iter_),
            "filas_analizadas": int(len(x)),
            "filas_limitadas_por_presupuesto": bool(len(datos) > MAX_FILAS_ENTRENAMIENTO),
        },
    )


def herramienta_mlp(configuracion: Configuracion) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def ejecutar(parametros: dict[str, Any]) -> dict[str, Any]:
        ruta = parametros.get("csv")
        objetivo = parametros.get("columna_objetivo")
        if not isinstance(ruta, str) or not isinstance(objetivo, str):
            raise ValueError("El experimento MLP requiere CSV y columna objetivo declarados.")
        return entrenar_mlp_tabular(leer_csv_seguro(configuracion, ruta), objetivo).model_dump(mode="json")

    return ejecutar
