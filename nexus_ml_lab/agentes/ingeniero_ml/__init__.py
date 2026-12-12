"""Entrenamiento acotado de pipelines tabulares sin persistir modelos ejecutables."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ...configuracion import Configuracion
from ...datos import leer_csv_seguro
from ...modelos import EstadoResultado, Evidencia, ResultadoAgente
from ..utilidades_tabulares import MAX_FILAS_ENTRENAMIENTO, pipeline_clasificacion, preparar_variables_numericas


def entrenar_baseline(datos: pd.DataFrame, objetivo: str) -> ResultadoAgente:
    """Entrena un baseline reproducible en una partición holdout, sin serializarlo."""
    x, y, clasificacion = preparar_variables_numericas(datos, objetivo)
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y if clasificacion else None,
    )
    if clasificacion:
        modelo = pipeline_clasificacion()
        modelo.fit(x_train, y_train)
        predicciones = modelo.predict(x_test)
        metricas: dict[str, float | int | str | bool | None] = {
            "accuracy": float(accuracy_score(y_test, predicciones)),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, predicciones)),
            "f1_macro": float(f1_score(y_test, predicciones, average="macro", zero_division=0)),
            "tipo_problema": "clasificacion",
        }
        nombre_modelo = "LogisticRegression"
    else:
        modelo = Pipeline(
            [
                ("imputador", SimpleImputer(strategy="median")),
                (
                    "modelo",
                    RandomForestRegressor(n_estimators=100, max_depth=8, n_jobs=1, random_state=42),
                ),
            ]
        )
        modelo.fit(x_train, y_train.astype(float))
        predicciones = modelo.predict(x_test)
        metricas = {
            "mae": float(mean_absolute_error(y_test.astype(float), predicciones)),
            "r2": float(r2_score(y_test.astype(float), predicciones)),
            "tipo_problema": "regresion",
        }
        nombre_modelo = "RandomForestRegressor"
    valores = [valor for valor in metricas.values() if isinstance(valor, float)]
    if not all(np.isfinite(valores)):
        raise ValueError("El baseline generó una métrica no finita.")
    return ResultadoAgente(
        agente="ingeniero_ml",
        estado=EstadoResultado.COMPLETADO,
        resumen=(
            f"Baseline {nombre_modelo} entrenado con {len(x_train)} filas y evaluado en {len(x_test)} filas. "
            "El modelo queda en memoria y no se serializa."
        ),
        evidencias=[
            Evidencia(
                fuente="partición holdout reproducible",
                extracto=(
                    f"semilla=42; train={len(x_train)}; test={len(x_test)}; "
                    f"predictores_numericos={list(x.columns)[:30]}"
                ),
            )
        ],
        metricas={
            **metricas,
            "modelo": nombre_modelo,
            "filas_analizadas": int(len(x)),
            "filas_limitadas_por_presupuesto": bool(len(datos) > MAX_FILAS_ENTRENAMIENTO),
        },
    )


def herramienta_entrenar_baseline(configuracion: Configuracion) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def ejecutar(parametros: dict[str, Any]) -> dict[str, Any]:
        ruta = parametros.get("csv")
        objetivo = parametros.get("columna_objetivo")
        if not isinstance(ruta, str) or not isinstance(objetivo, str):
            raise ValueError("El entrenamiento requiere CSV y columna objetivo declarados.")
        resultado = entrenar_baseline(leer_csv_seguro(configuracion, ruta), objetivo)
        return resultado.model_dump(mode="json")

    return ejecutar
