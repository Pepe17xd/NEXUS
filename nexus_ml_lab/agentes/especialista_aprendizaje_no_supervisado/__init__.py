"""Clustering KMeans reproducible sobre variables numéricas de un CSV local."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from ...configuracion import Configuracion
from ...datos import leer_csv_seguro
from ...modelos import EstadoResultado, Evidencia, ResultadoAgente


def agrupar_datos(datos: pd.DataFrame) -> ResultadoAgente:
    """Selecciona K entre 2 y 5 con silhouette; limita filas y columnas de cómputo."""
    numericos = datos.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
    numericos = numericos.dropna(axis=1, how="all").iloc[:5000, :30]
    if numericos.empty or len(numericos) < 4:
        raise ValueError("Se requieren cuatro filas y al menos una columna numérica para clustering.")
    x = SimpleImputer(strategy="median").fit_transform(numericos)
    x = StandardScaler().fit_transform(x)
    cantidad_filas_distintas = len(np.unique(x, axis=0))
    max_k = min(5, len(x) - 1, cantidad_filas_distintas - 1)
    if max_k < 2:
        raise ValueError("Se necesitan al menos tres observaciones numéricas distintas.")
    mejor: tuple[float, int, np.ndarray] | None = None
    for k in range(2, max_k + 1):
        modelo = KMeans(n_clusters=k, n_init=10, random_state=42)
        etiquetas = modelo.fit_predict(x)
        puntuacion = float(silhouette_score(x, etiquetas, sample_size=min(len(x), 2000), random_state=42))
        if mejor is None or puntuacion > mejor[0]:
            mejor = (puntuacion, k, etiquetas)
    if mejor is None or not np.isfinite(mejor[0]):
        raise ValueError("No se pudo obtener un score silhouette finito.")
    recuentos = Counter(int(etiqueta) for etiqueta in mejor[2])
    distribucion = ", ".join(f"cluster_{etiqueta}={cantidad}" for etiqueta, cantidad in sorted(recuentos.items()))
    return ResultadoAgente(
        agente="especialista_aprendizaje_no_supervisado",
        estado=EstadoResultado.COMPLETADO,
        resumen=f"KMeans seleccionó k={mejor[1]} por silhouette; distribución: {distribucion}.",
        evidencias=[
            Evidencia(
                fuente="KMeans y silhouette",
                extracto=f"semilla=42; k={mejor[1]}; score={mejor[0]:.4f}; filas={len(x)}; columnas={x.shape[1]}",
            )
        ],
        metricas={
            "clusters": mejor[1],
            "silhouette": mejor[0],
            "filas": int(len(x)),
            "columnas_numericas": int(x.shape[1]),
        },
    )


def herramienta_clustering(configuracion: Configuracion) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def ejecutar(parametros: dict[str, Any]) -> dict[str, Any]:
        ruta = parametros.get("csv")
        if not isinstance(ruta, str):
            raise ValueError("El clustering requiere una ruta CSV.")
        return agrupar_datos(leer_csv_seguro(configuracion, ruta)).model_dump(mode="json")

    return ejecutar
