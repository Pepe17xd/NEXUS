"""Modelos de intercambio validados entre el flujo y los agentes."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator


class EstadoResultado(StrEnum):
    COMPLETADO = "completado"
    SIN_EVIDENCIA = "sin_evidencia"
    ERROR = "error"
    NO_DISPONIBLE = "no_disponible"


class Evidencia(BaseModel):
    """Referencia comprobable a una fuente local o a una medición."""

    fuente: str = Field(min_length=1, max_length=500)
    linea_inicio: int | None = Field(default=None, ge=1)
    linea_fin: int | None = Field(default=None, ge=1)
    extracto: str = Field(min_length=1, max_length=1200)


class Hallazgo(BaseModel):
    codigo: str = Field(min_length=1, max_length=80)
    severidad: str = Field(pattern="^(critica|alta|media|baja|informativa)$")
    titulo: str = Field(min_length=1, max_length=240)
    detalle: str = Field(min_length=1, max_length=2000)
    evidencias: list[Evidencia] = Field(default_factory=list, max_length=30)


class ResultadoAgente(BaseModel):
    agente: str
    tarea_id: str | None = None
    estado: EstadoResultado
    resumen: str = Field(max_length=4000)
    hallazgos: list[Hallazgo] = Field(default_factory=list, max_length=200)
    evidencias: list[Evidencia] = Field(default_factory=list, max_length=100)
    metricas: dict[str, float | int | str | bool | None] = Field(default_factory=dict)


class Solicitud(BaseModel):
    """Entrada controlada de una ejecución del laboratorio."""

    model_config = ConfigDict(str_strip_whitespace=True)

    objetivo: str = Field(min_length=3, max_length=4000)
    modo_autonomo: bool = False
    fuentes: list[str] = Field(default_factory=list, max_length=30)
    csv: str | None = Field(default=None, max_length=500)
    columna_objetivo: str | None = Field(default=None, max_length=200)
    columna_grupo: str | None = Field(default=None, max_length=200)
    columna_tiempo: str | None = Field(default=None, max_length=200)
    columna_texto: str | None = Field(default=None, max_length=200)
    directorio_imagenes: str | None = Field(default=None, max_length=500)
    confirmar_problema: str | None = Field(
        default=None,
        pattern="^(clasificacion_binaria|clasificacion_multiclase|regresion)$",
    )
    presupuesto_experimentos: int = Field(default=5, ge=1, le=24)
    semilla: int = Field(default=42, ge=0, le=2**31 - 1)
    aprobaciones: list[str] = Field(default_factory=list, max_length=20)

    @field_validator("fuentes", "aprobaciones")
    @classmethod
    def validar_cadenas(cls, valores: list[str]) -> list[str]:
        if any(len(valor) > 500 for valor in valores):
            raise ValueError("Las rutas y aprobaciones no pueden superar 500 caracteres.")
        return valores


class Tarea(BaseModel):
    id: str
    agente: str
    herramienta: str
    objetivo: str
    parametros: dict[str, str | int | float | bool | None | list[str]] = Field(default_factory=dict)
    dependencias: list[str] = Field(default_factory=list, max_length=8)
    intento: int = Field(default=1, ge=1, le=3)
    razon_replanificacion: str | None = None


class InformeEjecucion(BaseModel):
    id_ejecucion: str
    objetivo: str
    tareas: list[Tarea]
    resultados: list[ResultadoAgente]
    verificacion: dict[str, str | int | float | bool]
    directorio_experimento: Path
    mensajes: list[str] = Field(default_factory=list)
    resumen_supervisor: str | None = Field(default=None, max_length=4000)
    procesamiento_externo: bool = False
