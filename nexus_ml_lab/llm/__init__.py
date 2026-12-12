"""Contratos y adaptadores de inferencia desacoplados del flujo de agentes."""

from .adaptador import (
    ErrorAutenticacionLLM,
    ErrorHTTPModelo,
    ErrorLLM,
    ErrorRespuestaLLM,
    ErrorTiempoLLM,
    ErrorTransporteLLM,
    ProveedorNemotron,
)
from .configuracion import ConfiguracionLLM, ErrorConfiguracionLLM
from .contratos import DefinicionFuncion, DefinicionHerramienta, MensajeLLM, RespuestaLLM, ToolCallLLM, UsoLLM

__all__ = [
    "ConfiguracionLLM",
    "DefinicionFuncion",
    "DefinicionHerramienta",
    "ErrorAutenticacionLLM",
    "ErrorConfiguracionLLM",
    "ErrorHTTPModelo",
    "ErrorLLM",
    "ErrorRespuestaLLM",
    "ErrorTiempoLLM",
    "ErrorTransporteLLM",
    "MensajeLLM",
    "ProveedorNemotron",
    "RespuestaLLM",
    "ToolCallLLM",
    "UsoLLM",
]
