"""Perfilado y sugerencia explicable del problema para un conjunto CSV."""

from __future__ import annotations

from enum import StrEnum

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict


class TipoProblema(StrEnum):
    CLASIFICACION_BINARIA = "clasificacion_binaria"
    CLASIFICACION_MULTICLASE = "clasificacion_multiclase"
    REGRESION = "regresion"


class PerfilColumnaCSV(BaseModel):
    """Estadísticas estructurales de una columna, sin enumerar sus valores."""

    model_config = ConfigDict(extra="forbid")

    nombre: str
    dtype: str
    tipo_detectado: str
    valores_distintos: int
    cardinalidad: float
    valores_ausentes: int
    porcentaje_ausente: float
    es_constante: bool
    posible_identificador: bool
    motivo_identificador: str | None = None
    minimo: float | None = None
    percentil_25: float | None = None
    mediana: float | None = None
    media: float | None = None
    percentil_75: float | None = None
    maximo: float | None = None
    valores_infinitos: int = 0
    anomalías_iqr: int = 0
    categorías_frecuentes: int | None = None


class RecomendacionProblemaCSV(BaseModel):
    """Sugerencia para clasificación/regresión que conserva las razones visibles."""

    model_config = ConfigDict(extra="forbid")

    columna_objetivo: str | None
    tipo_sugerido: TipoProblema | None
    tipo_confirmado: TipoProblema | None
    confirmacion_requerida: bool
    motivos: list[str]
    filas_objetivo_validas: int
    clases_observadas: int | None
    cardinalidad_objetivo: float | None


def es_posible_identificador(nombre: str, serie: pd.Series, filas: int) -> tuple[bool, str | None]:
    """Detecta identificadores por nombre o cardinalidad casi única."""
    normalizado = nombre.casefold().replace("-", "_").replace(" ", "_")
    tokens = set(normalizado.split("_"))
    nombre_id = bool(
        tokens.intersection({"id", "uuid", "guid", "identificador", "identifier", "clave"})
        or normalizado.endswith("_id")
    )
    if nombre_id:
        return True, "El nombre de columna parece identificar registros."
    distintos = int(serie.nunique(dropna=True))
    if filas >= 20 and distintos >= 20 and distintos / max(1, filas) >= 0.98:
        if pd.api.types.is_numeric_dtype(serie):
            valores = pd.to_numeric(serie, errors="coerce").dropna().to_numpy(dtype=float)
            if len(valores) >= 20 and np.all(np.isfinite(valores)) and np.allclose(valores, np.round(valores)):
                diferencias = np.diff(valores)
                if len(diferencias) and np.all(np.abs(diferencias) == 1):
                    return True, "La columna numérica es casi única y forma una secuencia entera consecutiva."
        else:
            return True, "La columna categórica tiene al menos 98% de valores únicos."
    return False, None


def perfilar_columna(nombre: str, serie: pd.Series, filas: int) -> PerfilColumnaCSV:
    ausentes = int(serie.isna().sum())
    distintos = int(serie.nunique(dropna=True))
    cardinalidad = distintos / max(1, filas)
    identificador, motivo_id = es_posible_identificador(nombre, serie, filas)
    if pd.api.types.is_bool_dtype(serie):
        tipo = "booleana"
    elif pd.api.types.is_numeric_dtype(serie):
        tipo = "numérica"
    elif pd.api.types.is_datetime64_any_dtype(serie):
        tipo = "temporal"
    else:
        tipo = "categórica"

    estadisticas: dict[str, float | int | None] = {
        "minimo": None,
        "percentil_25": None,
        "mediana": None,
        "media": None,
        "percentil_75": None,
        "maximo": None,
    }
    infinitos = 0
    anomalias = 0
    if tipo == "numérica":
        valores = pd.to_numeric(serie, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        finitos = valores[np.isfinite(valores)]
        infinitos = int(np.isinf(valores).sum())
        if len(finitos):
            p25, mediana, p75 = np.quantile(finitos, [0.25, 0.5, 0.75]).tolist()
            rango = float(p75 - p25)
            if rango > 0:
                anomalias = int(((finitos < p25 - 1.5 * rango) | (finitos > p75 + 1.5 * rango)).sum())
            estadisticas = {
                "minimo": float(np.min(finitos)),
                "percentil_25": float(p25),
                "mediana": float(mediana),
                "media": float(np.mean(finitos)),
                "percentil_75": float(p75),
                "maximo": float(np.max(finitos)),
            }

    return PerfilColumnaCSV(
        nombre=nombre,
        dtype=str(serie.dtype),
        tipo_detectado=tipo,
        valores_distintos=distintos,
        cardinalidad=float(cardinalidad),
        valores_ausentes=ausentes,
        porcentaje_ausente=ausentes / max(1, filas),
        es_constante=distintos <= 1,
        posible_identificador=identificador,
        motivo_identificador=motivo_id,
        valores_infinitos=infinitos,
        anomalías_iqr=anomalias,
        categorías_frecuentes=distintos if tipo in {"categórica", "booleana"} else None,
        **estadisticas,
    )


def perfilar_csv(datos: pd.DataFrame) -> list[PerfilColumnaCSV]:
    """Calcula tipos, ausentes, cardinalidad, estadísticas y valores extremos."""
    return [perfilar_columna(str(nombre), datos[nombre], len(datos)) for nombre in datos.columns]


def recomendar_problema(
    datos: pd.DataFrame,
    columna_objetivo: str | None,
    confirmar: TipoProblema | None = None,
    *,
    max_clases: int = 20,
    autor_confirmacion: str = "El usuario",
) -> RecomendacionProblemaCSV:
    """Sugiere una tarea y exige confirmación para objetivos numéricos ambiguos."""
    if columna_objetivo is None:
        return RecomendacionProblemaCSV(
            columna_objetivo=None,
            tipo_sugerido=None,
            tipo_confirmado=None,
            confirmacion_requerida=True,
            motivos=["No se seleccionó la columna objetivo; NEXUS no inferirá qué se debe predecir."],
            filas_objetivo_validas=0,
            clases_observadas=None,
            cardinalidad_objetivo=None,
        )
    if columna_objetivo not in datos.columns:
        raise ValueError(f"La columna objetivo {columna_objetivo!r} no existe en el CSV.")

    objetivo = datos[columna_objetivo].dropna()
    distintos = int(objetivo.nunique())
    cardinalidad = distintos / max(1, len(datos))
    if not len(objetivo) or distintos < 2:
        raise ValueError("La columna objetivo necesita al menos dos valores distintos y no nulos.")
    if distintos > max_clases and not pd.api.types.is_numeric_dtype(objetivo):
        raise ValueError(f"La clasificación supera el límite de {max_clases} clases.")

    motivos: list[str] = [
        f"La columna contiene {len(objetivo)} objetivos válidos y {distintos} valores distintos.",
        f"La cardinalidad relativa del objetivo es {cardinalidad:.3f}.",
    ]
    ambiguo = False
    if pd.api.types.is_bool_dtype(objetivo) or not pd.api.types.is_numeric_dtype(objetivo):
        sugerido = TipoProblema.CLASIFICACION_BINARIA if distintos == 2 else TipoProblema.CLASIFICACION_MULTICLASE
        motivos.append("El objetivo es categórico; sus valores se interpretan como etiquetas.")
        if distintos > max_clases:
            raise ValueError(f"La clasificación supera el límite de {max_clases} clases.")
    elif distintos == 2 and pd.api.types.is_integer_dtype(objetivo):
        sugerido = TipoProblema.CLASIFICACION_BINARIA
        motivos.append("El objetivo entero tiene exactamente dos clases.")
    elif distintos <= max_clases:
        sugerido = TipoProblema.CLASIFICACION_MULTICLASE
        ambiguo = True
        motivos.append(
            "El objetivo numérico tiene pocas categorías y podría representar etiquetas o una magnitud discreta."
        )
        motivos.append("Confirme clasificación multiclase o regresión antes de entrenar.")
    else:
        sugerido = TipoProblema.REGRESION
        motivos.append("El objetivo numérico tiene cardinalidad alta, compatible con una variable continua.")

    confirmado = confirmar or (None if ambiguo else sugerido)
    if confirmar is not None:
        motivos.append(f"{autor_confirmacion} confirmó explícitamente {confirmar.value}.")
    return RecomendacionProblemaCSV(
        columna_objetivo=columna_objetivo,
        tipo_sugerido=sugerido,
        tipo_confirmado=confirmado,
        confirmacion_requerida=confirmado is None,
        motivos=motivos,
        filas_objetivo_validas=int(len(objetivo)),
        clases_observadas=distintos,
        cardinalidad_objetivo=float(cardinalidad),
    )
