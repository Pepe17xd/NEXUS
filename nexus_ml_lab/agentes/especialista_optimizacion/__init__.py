"""Búsqueda de hiperparámetros acotada para un clasificador logístico."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from ...configuracion import Configuracion
from ...datos import leer_csv_seguro
from ...modelos import EstadoResultado, Evidencia, ResultadoAgente
from ..utilidades_tabulares import pipeline_clasificacion, preparar_variables_numericas


def optimizar_clasificador(datos: pd.DataFrame, objetivo: str) -> ResultadoAgente:
    """Busca una de cuatro regularizaciones usando CV estratificada y semilla fija."""
    x, y, clasificacion = preparar_variables_numericas(datos, objetivo)
    if not clasificacion:
        raise ValueError("La búsqueda inicial optimiza clasificación; no acepta objetivos continuos.")
    if int(y.value_counts().min()) < 3:
        raise ValueError("La validación cruzada de tres folds requiere tres filas por clase.")
    busqueda = GridSearchCV(
        estimator=pipeline_clasificacion(),
        param_grid={"modelo__alpha": [0.01, 0.1, 1.0, 10.0]},
        scoring="balanced_accuracy",
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
        n_jobs=1,
        refit=True,
        error_score="raise",
    )
    busqueda.fit(x, y)
    mejor_puntuacion = float(busqueda.best_score_)
    if not np.isfinite(mejor_puntuacion):
        raise ValueError("La optimización produjo un score no finito.")
    return ResultadoAgente(
        agente="especialista_optimizacion",
        estado=EstadoResultado.COMPLETADO,
        resumen=(
            f"Búsqueda exhaustiva en 4 valores de alpha y 3 folds completada; "
            f"alpha={busqueda.best_params_['modelo__alpha']} obtuvo balanced accuracy={mejor_puntuacion:.4f}."
        ),
        evidencias=[
            Evidencia(
                fuente="GridSearchCV",
                extracto=(
                    "param_grid_alpha=[0.01, 0.1, 1.0, 10.0]; folds=3; semilla=42; "
                    f"mejor_alpha={busqueda.best_params_['modelo__alpha']}"
                ),
            )
        ],
        metricas={
            "balanced_accuracy_cv": mejor_puntuacion,
            "mejor_alpha": float(busqueda.best_params_["modelo__alpha"]),
            "candidatos": 4,
            "folds": 3,
            "evaluaciones": int(len(busqueda.cv_results_["mean_test_score"])),
        },
    )


def herramienta_optimizacion(configuracion: Configuracion) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def ejecutar(parametros: dict[str, Any]) -> dict[str, Any]:
        ruta = parametros.get("csv")
        objetivo = parametros.get("columna_objetivo")
        if not isinstance(ruta, str) or not isinstance(objetivo, str):
            raise ValueError("La optimización requiere CSV y columna objetivo declarados.")
        return optimizar_clasificador(leer_csv_seguro(configuracion, ruta), objetivo).model_dump(mode="json")

    return ejecutar
