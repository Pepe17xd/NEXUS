"""Contratos tipados independientes del proveedor de lenguaje."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class MensajeLLM(BaseModel):
    """Mensaje normalizado para un endpoint de chat compatible con OpenAI."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = Field(default=None, max_length=100_000)
    tool_call_id: str | None = Field(default=None, max_length=200)


class DefinicionFuncion(BaseModel):
    """Definición declarativa de una función que el modelo puede proponer."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=100, pattern=r"^[a-zA-Z][a-zA-Z0-9_-]*$")
    description: str = Field(min_length=1, max_length=1000)
    parameters: dict[str, Any]


class DefinicionHerramienta(BaseModel):
    """Esquema API para una función; no contiene ni ejecuta el manejador."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["function"] = "function"
    function: DefinicionFuncion


class ToolCallLLM(BaseModel):
    """Llamada estructurada del modelo ya decodificada, aún no autorizada."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=200)
    nombre: str = Field(min_length=1, max_length=100)
    argumentos: dict[str, Any]


class UsoLLM(BaseModel):
    """Metadatos de consumo devueltos por el proveedor, si están disponibles."""

    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)


class RespuestaLLM(BaseModel):
    """Respuesta normalizada. No incluye cabeceras, clave ni razonamiento privado."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=300)
    modelo: str = Field(min_length=1, max_length=200)
    contenido: str | None = Field(default=None, max_length=100_000)
    llamadas_herramienta: list[ToolCallLLM] = Field(default_factory=list, max_length=32)
    uso: UsoLLM = Field(default_factory=UsoLLM)
    razon_fin: str | None = Field(default=None, max_length=100)
