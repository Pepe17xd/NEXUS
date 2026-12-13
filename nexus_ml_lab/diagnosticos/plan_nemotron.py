"""Valida una planificación real de Nemotron sin ejecutar tareas del plan."""

from __future__ import annotations

import argparse
import json
import os
import time
import traceback
import uuid
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from ..agentes.ejecutor import Ejecutor
from ..agentes.ingeniero_ml.analisis_csv import perfilar_csv
from ..agentes.planificador.supervisor import (
    _HERRAMIENTAS_CSV_AUTONOMAS,
    ColumnaEstructuralCSV,
    MetadatosEstructuralesCSV,
    PlanificadorNemotron,
)
from ..configuracion import Configuracion
from ..datos import leer_csv_seguro
from ..llm.adaptador import (
    URL_CHAT_NVIDIA,
    ErrorLLM,
    ProveedorChat,
    ProveedorNemotron,
)
from ..llm.configuracion import MODELO_NVIDIA_PREDETERMINADO, ConfiguracionLLM, ErrorConfiguracionLLM
from ..llm.contratos import DefinicionHerramienta, MensajeLLM, RespuestaLLM
from ..modelos import Solicitud
from ..seguridad import RegistroOperaciones, redactar_texto

_HERRAMIENTAS_CSV_ESPERADAS = {
    "interpretar_objetivo_csv": "cientifico_datos",
    "ejecutar_laboratorio_csv": "ingeniero_ml",
    "auditar_csv_laboratorio": "bug_hunter",
    "auditar_modelo_csv": "adversarial_agent",
    "auditar_modelo_entrenado_csv": "evaluador_modelos",
    "revisar_codigo_reproducible_csv": "revisor_codigo",
}
_CAMPOS_EVENTO_PERMITIDOS = (
    "evento",
    "proveedor",
    "modelo",
    "estado",
    "duracion_segundos",
    "codigo_http",
    "id_solicitud",
    "intentos_http",
    "diagnostico",
    "id_respuesta",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "llamadas_herramienta",
)


class ProveedorConCaptura:
    """Captura tool calls normalizadas sin guardar cuerpos HTTP ni credenciales."""

    def __init__(self, proveedor: ProveedorChat, al_cambiar_fase: Callable[[str], None]) -> None:
        self._proveedor = proveedor
        self._al_cambiar_fase = al_cambiar_fase
        self.llamadas_herramienta: list[dict[str, Any]] = []

    def completar(
        self,
        mensajes: Sequence[MensajeLLM],
        *,
        herramientas: Sequence[DefinicionHerramienta] = (),
        tool_choice: str | dict[str, Any] | None = None,
    ) -> RespuestaLLM:
        self._al_cambiar_fase("solicitud_nvidia")
        respuesta = self._proveedor.completar(
            mensajes,
            herramientas=herramientas,
            tool_choice=tool_choice,
        )
        self._al_cambiar_fase("respuesta_y_tool_call")
        self.llamadas_herramienta = [
            {
                "id": llamada.id,
                "nombre": llamada.nombre,
                "argumentos": _argumentos_tarea_sanitizados(llamada.argumentos),
            }
            for llamada in respuesta.llamadas_herramienta
        ]
        return respuesta

    def transmitir(self, mensajes: Sequence[MensajeLLM]) -> Iterator[str]:
        yield from self._proveedor.transmitir(mensajes)


def _argumentos_tarea_sanitizados(argumentos: dict[str, Any]) -> dict[str, Any]:
    """Conserva campos de control y omite parámetros que se fijan localmente."""
    tareas = argumentos.get("tareas")
    if not isinstance(tareas, list):
        return {"claves_recibidas": sorted(str(clave)[:80] for clave in argumentos)[:30]}
    saneadas: list[dict[str, Any]] = []
    for item in tareas[:8]:
        if not isinstance(item, dict):
            saneadas.append({"entrada": "elemento_no_objeto"})
            continue
        tarea: dict[str, Any] = {}
        for clave in ("id", "agente", "herramienta", "objetivo"):
            valor = item.get(clave)
            if isinstance(valor, str):
                tarea[clave] = redactar_texto(valor)[:500]
        dependencias = item.get("dependencias")
        if isinstance(dependencias, list):
            tarea["dependencias"] = [redactar_texto(valor)[:80] for valor in dependencias[:8] if isinstance(valor, str)]
        tarea["parametros"] = "omitidos: NEXUS los fija localmente y no ejecutará el plan"
        saneadas.append(tarea)
    return {"tareas": saneadas, "cantidad_tareas_recibidas": len(tareas)}


def _metadatos_estructurales(datos: Any) -> MetadatosEstructuralesCSV:
    perfiles = perfilar_csv(datos)
    return MetadatosEstructuralesCSV(
        filas=len(datos),
        columnas=[
            ColumnaEstructuralCSV(
                nombre=perfil.nombre,
                dtype=perfil.dtype,
                tipo_detectado=perfil.tipo_detectado,
                valores_distintos=perfil.valores_distintos,
                valores_ausentes=perfil.valores_ausentes,
                porcentaje_ausente=perfil.porcentaje_ausente,
                es_constante=perfil.es_constante,
                posible_identificador=perfil.posible_identificador,
            )
            for perfil in perfiles
        ],
    )


def _validar_catalogo(ejecutor: Ejecutor) -> list[dict[str, str]]:
    if _HERRAMIENTAS_CSV_AUTONOMAS != frozenset(_HERRAMIENTAS_CSV_ESPERADAS):
        raise RuntimeError("La allowlist CSV autónoma cambió; revise el diagnóstico antes de enviar una solicitud.")
    registrados = {
        str(capacidad["herramienta"]): str(capacidad["agente"])
        for capacidad in ejecutor.capacidades_publicas()
        if capacidad["herramienta"] in _HERRAMIENTAS_CSV_ESPERADAS
    }
    if registrados != _HERRAMIENTAS_CSV_ESPERADAS:
        raise RuntimeError("El registro de herramientas CSV no coincide con la allowlist autónoma esperada.")
    return [
        {"herramienta": herramienta, "agente": agente}
        for herramienta, agente in sorted(registrados.items())
    ]


def _evento_sanitizado(evento: dict[str, object]) -> dict[str, object]:
    return {clave: evento[clave] for clave in _CAMPOS_EVENTO_PERMITIDOS if clave in evento}


def _error_sanitizado(error: BaseException, proveedor: ProveedorNemotron | None) -> dict[str, Any]:
    def mensaje_seguro(actual: BaseException) -> str:
        if isinstance(actual, ValidationError):
            return "Pydantic rechazó datos; se omiten detalles de entrada."
        texto = str(actual)
        if proveedor is not None:
            return proveedor.sanitizar_diagnostico(texto)
        return redactar_texto(texto)[:500]

    cadena: list[dict[str, str]] = []
    actual: BaseException | None = error
    vistos: set[int] = set()
    while actual is not None and id(actual) not in vistos and len(cadena) < 6:
        vistos.add(id(actual))
        cadena.append({"clase": type(actual).__name__, "mensaje_sanitizado": mensaje_seguro(actual)})
        actual = actual.__cause__ or actual.__context__

    marco = traceback.extract_tb(error.__traceback__)
    marcos_seguros = [
        {
            "archivo": Path(elemento.filename).name,
            "funcion": elemento.name[:120],
            "linea": elemento.lineno,
        }
        for elemento in marco[-20:]
    ]
    error_saneado: dict[str, Any] = {
        "clase_original": type(error).__name__,
        "mensaje_sanitizado": mensaje_seguro(error),
        "cadena_causas": cadena,
        "traceback": marcos_seguros,
    }
    if isinstance(error, OSError):
        error_saneado["errno"] = error.errno
    if isinstance(error, ErrorLLM):
        for nombre in ("codigo_http", "id_solicitud", "fase", "intentos"):
            valor = getattr(error, nombre, None)
            if valor is not None:
                error_saneado[nombre] = valor
    return error_saneado


def _guardar_evidencia(directorio: Path, evidencia: dict[str, Any]) -> Path:
    destino = directorio / "evidencia_plan.json"
    descriptor = os.open(
        destino,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
        0o600,
    )
    with os.fdopen(descriptor, "w", encoding="utf-8") as archivo:
        json.dump(evidencia, archivo, ensure_ascii=False, indent=2, default=str)
        archivo.write("\n")
        archivo.flush()
        os.fsync(archivo.fileno())
    return destino


def crear_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nexus-plan-nemotron",
        description="Consulta y valida un plan de Nemotron sin ejecutar tareas ni entrenar modelos.",
    )
    parser.add_argument("--raiz", type=Path, default=Path.cwd(), help="Raíz del proyecto NEXUS.")
    parser.add_argument("--csv", required=True, help="CSV local cuyo esquema se compartirá como metadatos agregados.")
    parser.add_argument("--instruccion", required=True, help="Archivo de texto con el objetivo en lenguaje natural.")
    parser.add_argument(
        "--presupuesto-experimentos",
        type=int,
        default=5,
        choices=range(1, 25),
        metavar="1..24",
        help="Se registra localmente para el eventual plan; en este comando no se entrena.",
    )
    parser.add_argument("--semilla", type=int, default=42, help="Semilla local de configuración.")
    return parser


def ejecutar_diagnostico(
    *,
    raiz: Path,
    csv: str,
    instruccion: str,
    presupuesto_experimentos: int = 5,
    semilla: int = 42,
) -> tuple[int, Path, dict[str, Any]]:
    """Hace una única planificación real y persiste evidencia incluso ante errores controlados."""
    configuracion = Configuracion(raiz=raiz, max_segundos=180.0)
    id_ejecucion = f"plan-nemotron-{uuid.uuid4().hex}"
    directorio = configuracion.crear_experimento(id_ejecucion)
    inicio = time.monotonic()
    eventos_llm: list[dict[str, object]] = []
    proveedor_real: ProveedorNemotron | None = None
    capturador: ProveedorConCaptura | None = None
    fase = "preparacion_local"
    evidencia: dict[str, Any] = {
        "id_ejecucion": id_ejecucion,
        "estado": "fallida",
        "fase": fase,
        "solicitudes_http": 0,
        "endpoint": URL_CHAT_NVIDIA,
        "modelo_esperado": MODELO_NVIDIA_PREDETERMINADO,
        "catalogo_autorizado": [],
        "metadatos_enviados": None,
        "respuesta_http": [],
        "tool_calls": [],
        "plan_parseado": None,
        "validacion": {"aceptado": False},
        "tareas_ejecutadas": 0,
        "agentes_ejecutados": 0,
        "entrenamiento_ejecutado": False,
    }

    def cambiar_fase(nueva: str) -> None:
        nonlocal fase
        fase = nueva
        evidencia["fase"] = nueva

    try:
        configuracion_llm = ConfiguracionLLM.desde_entorno(configuracion.raiz)
        if configuracion_llm.proveedor != "nvidia" or configuracion_llm.api_key is None:
            raise ErrorConfiguracionLLM("Configure NEXUS_LLM_PROVIDER=nvidia y NVIDIA_API_KEY para esta prueba.")
        if configuracion_llm.modelo != MODELO_NVIDIA_PREDETERMINADO:
            raise ErrorConfiguracionLLM("El diagnóstico exige el modelo Nemotron configurado para NEXUS.")
        # Esta prueba controlada no repite una solicitud cuyo resultado pudiera quedar incierto.
        configuracion_llm = configuracion_llm.model_copy(update={"reintentos": 0})

        ruta_csv = configuracion.ruta_confinada(csv)
        ruta_instruccion = configuracion.ruta_confinada(instruccion)
        texto_objetivo = ruta_instruccion.read_text(encoding="utf-8").strip()
        if len(texto_objetivo) < 3:
            raise ValueError("La instrucción debe contener al menos tres caracteres útiles.")
        cambiar_fase("perfilado_local")
        datos = leer_csv_seguro(configuracion, str(ruta_csv))
        metadatos = _metadatos_estructurales(datos)
        evidencia["metadatos_enviados"] = metadatos.model_dump(mode="json")

        solicitud = Solicitud(
            objetivo=texto_objetivo,
            modo_autonomo=True,
            csv=str(ruta_csv.relative_to(configuracion.raiz)),
            presupuesto_experimentos=presupuesto_experimentos,
            semilla=semilla,
        )
        ejecutor = Ejecutor(configuracion, RegistroOperaciones(configuracion))
        evidencia["catalogo_autorizado"] = _validar_catalogo(ejecutor)

        proveedor_real = ProveedorNemotron(configuracion_llm, registrar=eventos_llm.append)
        capturador = ProveedorConCaptura(proveedor_real, cambiar_fase)
        supervisor = PlanificadorNemotron(capturador, ejecutor, configuracion.max_tareas)
        cambiar_fase("parser_y_validador_local")
        tareas, mensajes = supervisor.planificar(
            solicitud,
            metadatos_estructurales=metadatos,
            al_cambiar_fase=cambiar_fase,
        )
        evidencia["plan_parseado"] = [
            {
                "id": tarea.id,
                "agente": tarea.agente,
                "herramienta": tarea.herramienta,
                "objetivo": redactar_texto(tarea.objetivo)[:500],
                "dependencias": tarea.dependencias,
                "parametros": "omitidos: fijados localmente; ninguna tarea se ejecutó",
            }
            for tarea in tareas
        ]
        evidencia["validacion"] = {"aceptado": True, "mensajes": mensajes}
        evidencia["estado"] = "plan_aceptado_no_ejecutado"
        cambiar_fase("plan_validado")
    except Exception as error:
        evidencia["estado"] = "fallida"
        evidencia["error"] = _error_sanitizado(error, proveedor_real)
    finally:
        if capturador is not None:
            evidencia["tool_calls"] = capturador.llamadas_herramienta
        evidencia["respuesta_http"] = [_evento_sanitizado(evento) for evento in eventos_llm]
        evidencia["solicitudes_http"] = sum(1 for evento in eventos_llm if evento.get("evento") == "llm")
        evidencia["duracion_total_segundos"] = round(time.monotonic() - inicio, 4)
        evidencia["tokens"] = {
            clave: evento.get(clave)
            for evento in reversed(eventos_llm)
            for clave in ("prompt_tokens", "completion_tokens", "total_tokens")
            if clave in evento
        }
        if proveedor_real is not None:
            proveedor_real.cerrar()
        ruta_evidencia = _guardar_evidencia(directorio, evidencia)
    return (0 if evidencia["validacion"]["aceptado"] else 2), ruta_evidencia, evidencia


def main(argv: Sequence[str] | None = None) -> int:
    argumentos = crear_parser().parse_args(argv)
    try:
        codigo, ruta, evidencia = ejecutar_diagnostico(
            raiz=argumentos.raiz,
            csv=argumentos.csv,
            instruccion=argumentos.instruccion,
            presupuesto_experimentos=argumentos.presupuesto_experimentos,
            semilla=argumentos.semilla,
        )
    except (OSError, ValueError) as error:
        print(f"No se pudo preparar el diagnóstico: {redactar_texto(str(error))}")
        return 2
    print(f"Estado: {evidencia['estado']}")
    print(f"Solicitudes HTTP registradas: {evidencia['solicitudes_http']}")
    print(f"Evidencia: {ruta}")
    if codigo != 0:
        print("La planificación no fue aceptada; consulte el error saneado en la evidencia.")
    else:
        print("Plan validado. No se ejecutaron agentes, tareas ni entrenamiento.")
    return codigo


if __name__ == "__main__":
    raise SystemExit(main())
