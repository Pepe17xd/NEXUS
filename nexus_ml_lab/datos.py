"""Carga restringida de CSV; no deserializa objetos ni accede a rutas externas."""

from __future__ import annotations

import csv

import pandas as pd

from .configuracion import Configuracion


def leer_csv_seguro(configuracion: Configuracion, ruta: str) -> pd.DataFrame:
    archivo = configuracion.ruta_confinada(ruta)
    with archivo.open("r", encoding="utf-8-sig", newline="") as flujo:
        lector = csv.reader(flujo)
        encabezado = next(lector, None)
        filas = 0
        for _ in lector:
            filas += 1
            if filas > configuracion.max_filas_csv:
                raise ValueError(f"El CSV supera el límite de {configuracion.max_filas_csv} filas.")
    if not encabezado:
        raise ValueError("El CSV no tiene encabezado.")
    if len(encabezado) > 300:
        raise ValueError("El CSV supera el máximo de 300 columnas.")
    if len(set(encabezado)) != len(encabezado):
        raise ValueError("El CSV contiene nombres de columnas repetidos.")
    datos = pd.read_csv(
        archivo,
        encoding="utf-8-sig",
        nrows=configuracion.max_filas_csv,
        on_bad_lines="error",
        low_memory=False,
    )
    if len(datos.columns) != len(encabezado):
        raise ValueError("No se pudo interpretar el encabezado CSV de forma consistente.")
    return datos
