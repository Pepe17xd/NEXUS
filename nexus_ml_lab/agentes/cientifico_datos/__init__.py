"""Perfilado exploratorio reproducible de conjuntos tabulares locales."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd

from ...configuracion import Configuracion
from ...datos import leer_csv_seguro
from ...modelos import EstadoResultado, Evidencia, Hallazgo, ResultadoAgente


def perfilar_datos(datos: pd.DataFrame) -> ResultadoAgente:
    """Resume estructura, ausentes y duplicados sin revelar valores de filas."""
    if not len(datos.columns):
        return ResultadoAgente(
            agente="cientifico_datos",
            estado=EstadoResultado.SIN_EVIDENCIA,
            resumen="El CSV no contiene columnas para perfilar.",
        )
    total_celdas = max(1, len(datos) * len(datos.columns))
    celdas_ausentes = int(datos.isna().sum().sum())
    duplicados = int(datos.duplicated().sum())
    hallazgos: list[Hallazgo] = []
    for columna in datos.columns:
        ausentes = int(datos[columna].isna().sum())
        if ausentes:
            porcentaje = ausentes / max(1, len(datos))
            hallazgos.append(
                Hallazgo(
                    codigo="EDA_VALORES_AUSENTES",
                    severidad="media" if porcentaje >= 0.2 else "informativa",
                    titulo=f"Valores ausentes en {columna}",
                    detalle=f"{ausentes} de {len(datos)} filas ({porcentaje:.1%}) no tienen valor.",
                    evidencias=[Evidencia(fuente="CSV", extracto=f"columna={columna}; ausentes={ausentes}")],
                )
            )
        if len(datos) and datos[columna].nunique(dropna=True) <= 1:
            hallazgos.append(
                Hallazgo(
                    codigo="EDA_COLUMNA_CONSTANTE",
                    severidad="baja",
                    titulo=f"Columna constante: {columna}",
                    detalle="La columna tiene cero o un valor distinto; no aporta variación al análisis.",
                    evidencias=[Evidencia(fuente="CSV", extracto=f"columna={columna}; valores_distintos<=1")],
                )
            )
    if duplicados:
        hallazgos.append(
            Hallazgo(
                codigo="EDA_FILAS_DUPLICADAS",
                severidad="informativa",
                titulo="Filas duplicadas",
                detalle=f"Se encontraron {duplicados} filas idénticas.",
                evidencias=[Evidencia(fuente="CSV", extracto=f"filas_duplicadas={duplicados}")],
            )
        )
    return ResultadoAgente(
        agente="cientifico_datos",
        estado=EstadoResultado.COMPLETADO,
        resumen=(
            f"Perfilado de {len(datos)} filas y {len(datos.columns)} columnas; "
            f"ausencia global {celdas_ausentes / total_celdas:.1%}; filas duplicadas {duplicados}."
        ),
        hallazgos=hallazgos[:200],
        evidencias=[hallazgo.evidencias[0] for hallazgo in hallazgos[:100]],
        metricas={
            "filas": int(len(datos)),
            "columnas": int(len(datos.columns)),
            "columnas_numericas": int(len(datos.select_dtypes(include="number").columns)),
            "filas_duplicadas": duplicados,
            "celdas_ausentes": celdas_ausentes,
            "porcentaje_ausente": celdas_ausentes / total_celdas,
        },
    )


def herramienta_perfil_datos(configuracion: Configuracion) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Construye el manejador de perfilado para el registro de herramientas."""

    def ejecutar(parametros: dict[str, Any]) -> dict[str, Any]:
        ruta = parametros.get("csv")
        if not isinstance(ruta, str):
            raise ValueError("El perfilado de datos requiere una ruta CSV.")
        return perfilar_datos(leer_csv_seguro(configuracion, ruta)).model_dump(mode="json")

    return ejecutar
