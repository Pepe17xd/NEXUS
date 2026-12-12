"""Clasificación textual local con TF-IDF y evaluación holdout reproducible."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ...configuracion import Configuracion
from ...datos import leer_csv_seguro
from ...modelos import EstadoResultado, Evidencia, ResultadoAgente
from ..utilidades_tabulares import MAX_FILAS_ENTRENAMIENTO


def clasificar_texto(datos: pd.DataFrame, columna_texto: str, columna_objetivo: str) -> ResultadoAgente:
    """Entrena una clasificación de texto acotada; nunca devuelve documentos ni tokens."""
    if columna_texto not in datos.columns or columna_objetivo not in datos.columns:
        raise ValueError("Las columnas de texto y objetivo deben existir en el CSV.")
    muestra = datos[[columna_texto, columna_objetivo]].head(MAX_FILAS_ENTRENAMIENTO).dropna()
    textos = muestra[columna_texto].astype(str).str.slice(0, 10_000)
    etiquetas = muestra[columna_objetivo]
    conteos = etiquetas.value_counts()
    if len(conteos) < 2 or conteos.min() < 2:
        raise ValueError("La clasificación NLP requiere dos o más clases con al menos dos filas cada una.")
    if len(muestra) < 8:
        raise ValueError("Se requieren al menos ocho ejemplos de texto.")
    x_train, x_test, y_train, y_test = train_test_split(
        textos,
        etiquetas,
        test_size=0.25,
        random_state=42,
        stratify=etiquetas,
    )
    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(strip_accents="unicode", ngram_range=(1, 2), max_features=10_000)),
            ("modelo", LogisticRegression(max_iter=500, class_weight="balanced", random_state=42)),
        ]
    )
    pipeline.fit(x_train, y_train)
    predicciones = pipeline.predict(x_test)
    accuracy = float(accuracy_score(y_test, predicciones))
    f1 = float(f1_score(y_test, predicciones, average="macro", zero_division=0))
    if not np.isfinite(accuracy) or not np.isfinite(f1):
        raise ValueError("La evaluación NLP produjo una métrica no finita.")
    return ResultadoAgente(
        agente="especialista_nlp",
        estado=EstadoResultado.COMPLETADO,
        resumen=(
            f"Baseline de clasificación textual entrenado con {len(x_train)} ejemplos y evaluado "
            f"con {len(x_test)} ejemplos; el texto bruto no se guardó en el informe."
        ),
        evidencias=[
            Evidencia(
                fuente="partición NLP holdout",
                extracto=(
                    f"columna_texto={columna_texto}; columna_objetivo={columna_objetivo}; "
                    f"train={len(x_train)}; test={len(x_test)}; ngramas=(1, 2); semilla=42"
                ),
            )
        ],
        metricas={
            "accuracy": accuracy,
            "f1_macro": f1,
            "clases": int(etiquetas.nunique()),
            "ejemplos": int(len(muestra)),
            "filas_limitadas_por_presupuesto": bool(len(datos) > MAX_FILAS_ENTRENAMIENTO),
        },
    )


def herramienta_clasificar_texto(configuracion: Configuracion) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def ejecutar(parametros: dict[str, Any]) -> dict[str, Any]:
        ruta = parametros.get("csv")
        columna_texto = parametros.get("columna_texto")
        objetivo = parametros.get("columna_objetivo")
        if not isinstance(ruta, str) or not ruta:
            raise ValueError("La tarea NLP requiere una ruta CSV.")
        if not isinstance(columna_texto, str) or not columna_texto:
            raise ValueError("La tarea NLP requiere una columna de texto.")
        if not isinstance(objetivo, str) or not objetivo:
            raise ValueError("La tarea NLP requiere CSV, columna de texto y columna objetivo declarados.")
        resultado = clasificar_texto(leer_csv_seguro(configuracion, ruta), columna_texto, objetivo)
        return resultado.model_dump(mode="json")

    return ejecutar
