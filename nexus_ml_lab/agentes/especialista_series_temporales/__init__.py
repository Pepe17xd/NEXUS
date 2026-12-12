"""Pronóstico de serie univariada mediante cortes cronológicos sin fuga del futuro."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from ...configuracion import Configuracion
from ...datos import leer_csv_seguro
from ...modelos import EstadoResultado, Evidencia, ResultadoAgente


def pronosticar_serie(datos: pd.DataFrame, columna_tiempo: str, objetivo: str) -> ResultadoAgente:
    """Compara regresión autorregresiva lineal con baseline de último valor."""
    if columna_tiempo not in datos.columns or objetivo not in datos.columns:
        raise ValueError("Las columnas temporal y objetivo deben existir en el CSV.")
    temporal = pd.to_datetime(datos[columna_tiempo], errors="coerce", utc=True)
    valores = pd.to_numeric(datos[objetivo], errors="coerce")
    serie = pd.DataFrame({"tiempo": temporal, "valor": valores}).dropna().sort_values("tiempo", kind="stable")
    if serie["tiempo"].duplicated().any():
        raise ValueError("La serie contiene marcas temporales duplicadas; resuélvalas antes del pronóstico.")
    if not np.isfinite(serie["valor"].to_numpy(dtype=float)).all():
        raise ValueError("La serie tiene valores infinitos no admitidos.")
    datos_serie = serie["valor"].to_numpy(dtype=float)
    fechas = serie["tiempo"].to_list()
    if len(datos_serie) < 20:
        raise ValueError("Se requieren al menos veinte observaciones válidas para el corte temporal.")
    rezagos = min(7, max(1, len(datos_serie) // 4))
    caracteristicas = np.asarray(
        [datos_serie[indice - rezagos : indice][::-1] for indice in range(rezagos, len(datos_serie))],
        dtype=float,
    )
    objetivos = datos_serie[rezagos:]
    fechas_objetivo = fechas[rezagos:]
    horizonte = max(1, int(np.ceil(len(objetivos) * 0.2)))
    corte = len(objetivos) - horizonte
    if corte < 5:
        raise ValueError("No hay suficientes periodos de entrenamiento antes del horizonte de prueba.")
    modelo = LinearRegression().fit(caracteristicas[:corte], objetivos[:corte])
    predicciones = modelo.predict(caracteristicas[corte:])
    base = caracteristicas[corte:, 0]
    mae = float(mean_absolute_error(objetivos[corte:], predicciones))
    rmse = float(root_mean_squared_error(objetivos[corte:], predicciones))
    mae_base = float(mean_absolute_error(objetivos[corte:], base))
    if not all(np.isfinite(valor) for valor in (mae, rmse, mae_base)):
        raise ValueError("El pronóstico generó métricas no finitas.")
    return ResultadoAgente(
        agente="especialista_series_temporales",
        estado=EstadoResultado.COMPLETADO,
        resumen=(
            f"Pronóstico univariado con {corte} muestras de entrenamiento y horizonte futuro de {horizonte} pasos. "
            "El corte mantuvo el orden cronológico."
        ),
        evidencias=[
            Evidencia(
                fuente="validación cronológica",
                extracto=(
                    f"tiempo={columna_tiempo}; objetivo={objetivo}; rezagos={rezagos}; "
                    f"primer_test={fechas_objetivo[corte].isoformat()}; último_test={fechas_objetivo[-1].isoformat()}"
                ),
            )
        ],
        metricas={
            "mae": mae,
            "rmse": rmse,
            "mae_baseline_ultimo_valor": mae_base,
            "observaciones": int(len(datos_serie)),
            "horizonte": horizonte,
            "rezagos": rezagos,
        },
    )


def herramienta_pronosticar(configuracion: Configuracion) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def ejecutar(parametros: dict[str, Any]) -> dict[str, Any]:
        ruta = parametros.get("csv")
        objetivo = parametros.get("columna_objetivo")
        columna_tiempo = parametros.get("columna_tiempo")
        if not isinstance(ruta, str) or not ruta:
            raise ValueError("El pronóstico requiere una ruta CSV.")
        if not isinstance(objetivo, str) or not objetivo:
            raise ValueError("El pronóstico requiere una columna objetivo.")
        if not isinstance(columna_tiempo, str) or not columna_tiempo:
            raise ValueError("El pronóstico requiere CSV, columna temporal y objetivo declarados.")
        return pronosticar_serie(leer_csv_seguro(configuracion, ruta), columna_tiempo, objetivo).model_dump(mode="json")

    return ejecutar
