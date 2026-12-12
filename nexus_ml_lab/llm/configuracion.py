"""Configuración segura para proveedores de inferencia."""

from __future__ import annotations

import os
import stat
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError

MODELO_NVIDIA_PREDETERMINADO = "nvidia/nemotron-3-ultra-550b-a55b"


class ErrorConfiguracionLLM(ValueError):
    """Error de configuración presentado sin incluir valores secretos."""


class ConfiguracionLLM(BaseModel):
    """Parámetros del adaptador; el endpoint no es configurable desde el modelo."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    proveedor: Literal["deshabilitado", "nvidia"] = "deshabilitado"
    api_key: SecretStr | None = None
    modelo: str = Field(default=MODELO_NVIDIA_PREDETERMINADO, min_length=1, max_length=200)
    timeout_segundos: float = Field(default=90.0, gt=0, le=600)
    reintentos: int = Field(default=1, ge=0, le=2)
    max_tokens: int = Field(default=4096, ge=1, le=32768)
    reasoning_effort: Literal["none", "medium", "high"] = "medium"

    @classmethod
    def desde_entorno(
        cls,
        raiz: Path,
        entorno: Mapping[str, str] | None = None,
    ) -> ConfiguracionLLM:
        """Lee el entorno y, si existe, `.env` del proyecto con permisos privados."""
        variables = dict(os.environ if entorno is None else entorno)
        archivo_env = raiz / ".env"
        valores_archivo: dict[str, str | None] = {}
        if archivo_env.exists() or archivo_env.is_symlink():
            if archivo_env.is_symlink() or not archivo_env.is_file():
                raise ErrorConfiguracionLLM("El archivo .env debe ser un archivo regular, no un enlace simbólico.")
            permisos = stat.S_IMODE(archivo_env.stat().st_mode)
            if permisos & 0o077:
                raise ErrorConfiguracionLLM("El archivo .env contiene credenciales y debe tener permisos 0600.")
            valores_archivo = dotenv_values(archivo_env)

        def obtener(nombre: str, predeterminado: str | None = None) -> str | None:
            valor = variables.get(nombre)
            if valor is not None:
                return valor
            return valores_archivo.get(nombre, predeterminado)

        proveedor = (obtener("NEXUS_LLM_PROVIDER", "deshabilitado") or "deshabilitado").strip().lower()
        if proveedor == "deshabilitado":
            return cls()
        if proveedor != "nvidia":
            raise ErrorConfiguracionLLM("NEXUS_LLM_PROVIDER solo admite 'deshabilitado' o 'nvidia'.")

        api_key = obtener("NVIDIA_API_KEY")
        if not api_key or not api_key.strip():
            raise ErrorConfiguracionLLM("NEXUS_LLM_PROVIDER=nvidia requiere configurar NVIDIA_API_KEY.")

        datos: dict[str, object] = {
            "proveedor": "nvidia",
            "api_key": api_key,
            "modelo": obtener("NEXUS_LLM_MODEL", MODELO_NVIDIA_PREDETERMINADO),
            "timeout_segundos": obtener("NEXUS_LLM_TIMEOUT", "90"),
            "reintentos": obtener("NEXUS_LLM_RETRIES", "1"),
            "max_tokens": obtener("NEXUS_LLM_MAX_TOKENS", "4096"),
            "reasoning_effort": obtener("NEXUS_LLM_REASONING_EFFORT", "medium"),
        }
        try:
            return cls.model_validate(datos)
        except ValidationError as error:
            raise ErrorConfiguracionLLM("La configuración de NEXUS LLM contiene valores inválidos.") from error

    @property
    def habilitado(self) -> bool:
        return self.proveedor != "deshabilitado"
