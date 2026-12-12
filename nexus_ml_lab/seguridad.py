"""Permisos explícitos, aprobación humana y registro sin datos sensibles."""

from __future__ import annotations

import json
import os
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel

from .configuracion import Configuracion


class Permiso(StrEnum):
    LEER_DOCUMENTOS = "leer_documentos"
    AUDITAR_CODIGO = "auditar_codigo"
    AUDITAR_DATOS = "auditar_datos"
    ANALIZAR_DATOS = "analizar_datos"
    ENTRENAR_MODELO = "entrenar_modelo"
    AUDITAR_IMAGENES = "auditar_imagenes"
    ANALIZAR_TEXTO = "analizar_texto"
    SIMULAR_RL = "simular_rl"
    OPTIMIZAR = "optimizar"
    EVALUAR_MODELO = "evaluar_modelo"
    REVISAR_CODIGO = "revisar_codigo"


class AprobacionRequerida(PermissionError):
    """La herramienta está declarada sensible y no recibió aprobación."""


class LimiteExcedido(TimeoutError):
    """La ejecución agotó el presupuesto cooperativo de tiempo."""


_PERMISOS_POR_AGENTE: dict[str, frozenset[Permiso]] = {
    "investigador_cientifico": frozenset({Permiso.LEER_DOCUMENTOS}),
    "bug_hunter": frozenset({Permiso.AUDITAR_CODIGO, Permiso.AUDITAR_DATOS}),
    "adversarial_agent": frozenset({Permiso.AUDITAR_DATOS}),
    "cientifico_datos": frozenset({Permiso.ANALIZAR_DATOS}),
    "ingeniero_ml": frozenset({Permiso.ENTRENAR_MODELO}),
    "especialista_deep_learning": frozenset({Permiso.ENTRENAR_MODELO}),
    "especialista_computer_vision": frozenset({Permiso.AUDITAR_IMAGENES}),
    "especialista_nlp": frozenset({Permiso.ANALIZAR_TEXTO}),
    "especialista_reinforcement_learning": frozenset({Permiso.SIMULAR_RL}),
    "especialista_series_temporales": frozenset({Permiso.ANALIZAR_DATOS}),
    "especialista_aprendizaje_no_supervisado": frozenset({Permiso.ANALIZAR_DATOS}),
    "especialista_optimizacion": frozenset({Permiso.OPTIMIZAR}),
    "evaluador_modelos": frozenset({Permiso.EVALUAR_MODELO}),
    "revisor_codigo": frozenset({Permiso.REVISAR_CODIGO}),
}
_CLAVES_SENSIBLES = re.compile(
    r"(?i)(api[_-]?key|token|secret|password|contraseña|authorization|credential|private[_-]?key)"
)
_SECRETO_EN_TEXTO = re.compile(
    r"(?i)(?:([A-Za-z0-9_-]*(?:api[_-]?key|token|secret|password|contraseña|authorization|credential|private[_-]?key)[A-Za-z0-9_-]*)\s*[:=]\s*[^\s,;]+"
    r"|(?<![A-Za-z0-9])(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,}"
    r"|AKIA[A-Z0-9]{16}|sk-[A-Za-z0-9_-]{20,})(?![A-Za-z0-9])"
    r"|https?://[^:@/\s]+:[^@/\s]+@)"
)


def redactar_texto(texto: str) -> str:
    """Redacta credenciales etiquetadas y formatos conocidos de tokens."""
    return _SECRETO_EN_TEXTO.sub(
        lambda coincidencia: f"{coincidencia.group(1)}=[REDACTADO]" if coincidencia.group(1) else "[REDACTADO]",
        texto,
    )


def redactar(valor: Any) -> Any:
    """Redacta campos y cadenas con formato de credencial antes de persistirlos."""
    if isinstance(valor, dict):
        return {
            str(clave): "[REDACTADO]" if _CLAVES_SENSIBLES.search(str(clave)) else redactar(dato)
            for clave, dato in valor.items()
        }
    if isinstance(valor, list):
        return [redactar(dato) for dato in valor]
    if isinstance(valor, tuple):
        return tuple(redactar(dato) for dato in valor)
    if isinstance(valor, str):
        return redactar_texto(valor)
    return valor


class RegistroOperaciones:
    """Bitácora JSONL que guarda metadatos, nunca los argumentos de las herramientas."""

    def __init__(self, configuracion: Configuracion) -> None:
        self._configuracion = configuracion
        self._bloqueo = threading.Lock()

    def registrar(self, evento: dict[str, Any]) -> None:
        carpeta = self._configuracion.directorio_datos / "logs"
        if self._configuracion.directorio_datos.is_symlink() or carpeta.is_symlink():
            raise PermissionError("El directorio de registros no puede ser un enlace simbólico.")
        carpeta.mkdir(parents=True, exist_ok=True, mode=0o700)
        ruta = carpeta / "operaciones.jsonl"
        linea = json.dumps(redactar(evento), ensure_ascii=False, default=str) + "\n"
        with self._bloqueo:
            descriptor = os.open(ruta, os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0), 0o600)
            try:
                with os.fdopen(descriptor, "a", encoding="utf-8") as archivo:
                    archivo.write(linea)
            except Exception:
                os.close(descriptor)
                raise


@dataclass(frozen=True, slots=True)
class Herramienta:
    nombre: str
    permiso: Permiso
    manejador: Callable[[dict[str, Any]], Any]
    descripcion: str = "Herramienta NEXUS con entradas validadas."
    esquema_parametros: type[BaseModel] | None = None
    timeout_segundos: float = 10.0
    requiere_aprobacion: bool = False


class RegistroHerramientas:
    """Lista cerrada de funciones; no evalúa código ni ejecuta comandos del sistema."""

    def __init__(self) -> None:
        self._herramientas: dict[str, Herramienta] = {}
        self._agentes: dict[str, frozenset[str]] = {}

    def registrar(self, agente: str, herramienta: Herramienta) -> None:
        if herramienta.nombre in self._herramientas:
            raise ValueError(f"Herramienta duplicada: {herramienta.nombre}")
        permisos = _PERMISOS_POR_AGENTE.get(agente, frozenset())
        if herramienta.permiso not in permisos:
            raise PermissionError(f"{agente} no tiene el permiso {herramienta.permiso}.")
        self._herramientas[herramienta.nombre] = herramienta
        self._agentes[agente] = self._agentes.get(agente, frozenset()) | {herramienta.nombre}

    def nombres_para(self, agente: str) -> frozenset[str]:
        return self._agentes.get(agente, frozenset())

    def invocar(
        self,
        agente: str,
        nombre: str,
        parametros: dict[str, Any],
        *,
        aprobaciones: frozenset[str] = frozenset(),
        limite_monotonic: float,
        registro: RegistroOperaciones,
    ) -> Any:
        if nombre not in self.nombres_para(agente):
            raise PermissionError(f"{agente} no tiene acceso a la herramienta {nombre}.")
        herramienta = self._herramientas[nombre]
        if herramienta.requiere_aprobacion and nombre not in aprobaciones:
            registro.registrar({"agente": agente, "herramienta": nombre, "estado": "requiere_aprobacion"})
            raise AprobacionRequerida(f"La acción {nombre} requiere aprobación humana explícita.")
        inicio = time.monotonic()
        if inicio >= limite_monotonic:
            raise LimiteExcedido("Se agotó el tiempo total de ejecución antes de llamar la herramienta.")
        registro.registrar({"agente": agente, "herramienta": nombre, "estado": "iniciada"})
        try:
            if herramienta.esquema_parametros is not None:
                validados = herramienta.esquema_parametros.model_validate(parametros)
                parametros_ejecutor = validados.model_dump(mode="python")
            else:
                parametros_ejecutor = parametros
            resultado = herramienta.manejador(parametros_ejecutor)
        except Exception as error:
            registro.registrar(
                {
                    "agente": agente,
                    "herramienta": nombre,
                    "estado": "error",
                    "tipo_error": type(error).__name__,
                }
            )
            raise
        duracion = time.monotonic() - inicio
        registro.registrar(
            {
                "agente": agente,
                "herramienta": nombre,
                "estado": "completada" if duracion <= herramienta.timeout_segundos else "limite_excedido",
                "duracion_segundos": round(duracion, 4),
                "fecha_utc": datetime.now(UTC).isoformat(),
            }
        )
        if duracion > herramienta.timeout_segundos or time.monotonic() > limite_monotonic:
            raise LimiteExcedido(f"La herramienta {nombre} excedió el límite de ejecución.")
        return resultado

    def capacidades_publicas(self) -> list[dict[str, Any]]:
        """Describe solo nombres y esquemas registrados; nunca expone manejadores."""
        capacidades: list[dict[str, Any]] = []
        for agente, nombres in sorted(self._agentes.items()):
            for nombre in sorted(nombres):
                herramienta = self._herramientas[nombre]
                esquema = (
                    herramienta.esquema_parametros.model_json_schema()
                    if herramienta.esquema_parametros is not None
                    else {"type": "object", "additionalProperties": False, "properties": {}}
                )
                capacidades.append(
                    {
                        "agente": agente,
                        "herramienta": nombre,
                        "descripcion": herramienta.descripcion,
                        "parametros": esquema,
                    }
                )
        return capacidades

    def validar_propuesta(self, agente: str, nombre: str, parametros: dict[str, Any]) -> dict[str, Any]:
        """Valida identidad, permiso y parámetros sin ejecutar la herramienta."""
        if nombre not in self.nombres_para(agente):
            raise PermissionError(f"{agente} no tiene acceso a la herramienta {nombre}.")
        herramienta = self._herramientas[nombre]
        if herramienta.esquema_parametros is None:
            if parametros:
                raise ValueError(f"La herramienta {nombre} no acepta parámetros.")
            return {}
        validados = herramienta.esquema_parametros.model_validate(parametros)
        return validados.model_dump(mode="python")


def permisos_publicos() -> dict[str, list[str]]:
    """Vista inmutable apta para presentar el catálogo de permisos."""
    return {agente: sorted(permiso.value for permiso in permisos) for agente, permisos in _PERMISOS_POR_AGENTE.items()}
