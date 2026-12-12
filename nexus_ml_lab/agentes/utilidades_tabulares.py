"""Funciones acotadas y compartidas para experimentos tabulares reproducibles."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MAX_FILAS_ENTRENAMIENTO = 10_000
MAX_COLUMNAS_NUMERICAS = 50
MAX_CLASES = 20


def preparar_variables_numericas(
    datos: pd.DataFrame,
    objetivo: str,
) -> tuple[pd.DataFrame, pd.Series, bool]:
    """Extrae predictores numéricos acotados y clasifica según el objetivo."""
    if objetivo not in datos.columns:
        raise ValueError(f"La columna objetivo {objetivo!r} no existe en el conjunto.")
    muestra = datos.head(MAX_FILAS_ENTRENAMIENTO).copy()
    y = muestra[objetivo]
    mascara = y.notna()
    y = y.loc[mascara]
    x = muestra.loc[mascara].drop(columns=[objetivo]).select_dtypes(include=[np.number])
    x = x.replace([np.inf, -np.inf], np.nan)
    x = x.dropna(axis=1, how="all").iloc[:, :MAX_COLUMNAS_NUMERICAS]
    if x.empty:
        raise ValueError("Se requiere al menos una columna predictora numérica con valores.")
    if len(x) < 8:
        raise ValueError("Se requieren al menos ocho filas con objetivo disponible.")
    clases = int(y.nunique(dropna=True))
    clasificacion = not pd.api.types.is_numeric_dtype(y) or clases <= MAX_CLASES
    if clasificacion and clases > MAX_CLASES:
        raise ValueError(f"La clasificación está limitada a {MAX_CLASES} clases.")
    if clasificacion and (clases < 2 or int(y.value_counts().min()) < 2):
        raise ValueError("La clasificación requiere al menos dos clases con dos filas cada una.")
    if not clasificacion and clases < 2:
        raise ValueError("La regresión requiere más de un valor objetivo.")
    return x, y, clasificacion


def pipeline_clasificacion(*, alpha: float = 1.0) -> Pipeline:
    """Pipeline de clasificación que ajusta imputación/escalado solo en el train."""
    return Pipeline(
        [
            ("imputador", SimpleImputer(strategy="median")),
            ("escalador", StandardScaler()),
            ("modelo", LogisticRegression(alpha=alpha, max_iter=500, class_weight="balanced", random_state=42)),
        ]
    )
