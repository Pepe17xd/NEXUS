"""Orquestador que gestiona experimentos aislados e informa resultados verificados."""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

from ...configuracion import Configuracion
from ...llm.adaptador import ProveedorChat
from ...modelos import InformeEjecucion, ResultadoAgente, Solicitud, Tarea
from ...seguridad import RegistroOperaciones, redactar
from ..ejecutor import Ejecutor
from ..ingeniero_ml.entrega_csv import finalizar_entrega_csv
from ..ingeniero_ml.laboratorio_csv import ContextoLaboratorioCSV
from ..planificador.supervisor import PlanificadorNemotron
from ..verificador.grafo import construir_grafo


class NexusMLLab:
    """Punto de entrada programático para NEXUS ML LAB."""

    def __init__(self, configuracion: Configuracion, proveedor_llm: ProveedorChat | None = None) -> None:
        self.configuracion = configuracion
        self.proveedor_llm = proveedor_llm

    def ejecutar(self, solicitud: Solicitud) -> InformeEjecucion:
        id_ejecucion = uuid.uuid4().hex[:16]
        asociar_ejecucion = getattr(self.proveedor_llm, "establecer_id_ejecucion", None)
        if callable(asociar_ejecucion):
            asociar_ejecucion(id_ejecucion)
        experimento = self.configuracion.crear_experimento(id_ejecucion)
        registro = RegistroOperaciones(self.configuracion)
        contexto_laboratorio = ContextoLaboratorioCSV()
        ejecutor = Ejecutor(
            self.configuracion,
            registro,
            directorio_experimento=experimento,
            contexto_laboratorio_csv=contexto_laboratorio,
        )
        if solicitud.modo_autonomo:
            contexto_laboratorio.proveedor_llm = self.proveedor_llm
        supervisor = (
            PlanificadorNemotron(self.proveedor_llm, ejecutor, self.configuracion.max_tareas)
            if self.proveedor_llm is not None
            else None
        )
        grafo = construir_grafo(
            self.configuracion,
            registro,
            proveedor_llm=self.proveedor_llm,
            ejecutor_existente=ejecutor,
            supervisor_existente=supervisor,
        )
        inicio = time.monotonic()
        estado_inicial: dict[str, Any] = {
            "id_ejecucion": id_ejecucion,
            "solicitud": solicitud.model_dump(mode="json"),
            "resultados": [],
            "verificaciones": [],
            "mensajes": [],
            "indice": 0,
            "reintentar": False,
            "limite_monotonic": inicio + self.configuracion.max_segundos,
        }
        estado = grafo.invoke(
            estado_inicial,
            config={"recursion_limit": 4 * self.configuracion.max_tareas * self.configuracion.max_intentos + 8},
        )
        tareas = [Tarea.model_validate(redactar(tarea)) for tarea in estado.get("tareas", [])]
        resultados = [ResultadoAgente.model_validate(redactar(resultado)) for resultado in estado.get("resultados", [])]
        verificaciones = list(estado.get("verificaciones", []))
        mensajes = [str(redactar(mensaje)) for mensaje in estado.get("mensajes", [])]
        resumen_supervisor: str | None = None
        if self.proveedor_llm is not None:
            mensajes.insert(
                0,
                "Aviso: la instrucción y metadatos estructurales de columnas se enviaron a NVIDIA; "
                "no se enviaron filas ni valores del CSV.",
            )
        if supervisor is not None and any(resultado.tarea_id is not None for resultado in resultados):
            try:
                resumen_supervisor = supervisor.redactar_informe(solicitud, resultados, verificaciones)
            except Exception as error:
                registro.registrar(
                    {
                        "evento": "llm_informe",
                        "proveedor": "nvidia",
                        "estado": "error",
                        "tipo_error": type(error).__name__,
                    }
                )
                mensajes.append("No se pudo generar la síntesis Nemotron; se conserva el informe tipado verificado.")
        informe = InformeEjecucion(
            id_ejecucion=id_ejecucion,
            objetivo=str(redactar(solicitud.objetivo)),
            tareas=tareas,
            resultados=resultados,
            verificacion={
                "tareas_planeadas": len(tareas),
                "resultados_emitidos": len(resultados),
                "verificaciones_emitidas": len(verificaciones),
                "resultados_validos": sum(1 for verificacion in verificaciones if verificacion["valido"]),
                "segundos": round(time.monotonic() - inicio, 4),
                "concurrencia_maxima": int(estado.get("concurrencia_maxima", 1)),
            },
            directorio_experimento=experimento,
            mensajes=mensajes,
            resumen_supervisor=resumen_supervisor,
            procesamiento_externo=self.proveedor_llm is not None,
        )
        if solicitud.modo_autonomo:
            try:
                carpeta_resultados = finalizar_entrega_csv(
                    self.configuracion,
                    contexto_laboratorio,
                    solicitud,
                    informe,
                    estado,
                    inicio,
                )
                if carpeta_resultados is not None:
                    informe.verificacion["directorio_resultados"] = str(
                        carpeta_resultados.relative_to(self.configuracion.raiz)
                    )
            except Exception as error:
                informe.mensajes.append(
                    f"La publicación de resultados no se completó: {type(error).__name__}. "
                    "El experimento privado conserva sus artefactos."
                )
        salida = experimento / "resultado.json"
        descriptor = os.open(salida, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as archivo:
            json.dump(redactar(informe.model_dump(mode="json")), archivo, ensure_ascii=False, indent=2)
            archivo.write("\n")
        return informe


def ejecutar_objetivo(
    objetivo: str,
    *,
    raiz: Path,
    fuentes: list[str] | None = None,
    csv: str | None = None,
    columna_objetivo: str | None = None,
    columna_grupo: str | None = None,
    aprobaciones: list[str] | None = None,
) -> InformeEjecucion:
    configuracion = Configuracion(raiz=raiz)
    solicitud = Solicitud(
        objetivo=objetivo,
        fuentes=fuentes or [],
        csv=csv,
        columna_objetivo=columna_objetivo,
        columna_grupo=columna_grupo,
        aprobaciones=aprobaciones or [],
    )
    return NexusMLLab(configuracion).ejecutar(solicitud)
