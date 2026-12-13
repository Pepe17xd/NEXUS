"""Flujo Planner-Executor-Verifier con dependencias y concurrencia acotada."""

from __future__ import annotations

import os
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypedDict, cast

from langgraph.graph import END, StateGraph

from ...configuracion import Configuracion
from ...llm.adaptador import ProveedorChat
from ...modelos import EstadoResultado, ResultadoAgente, Solicitud, Tarea
from ...seguridad import RegistroOperaciones, redactar_texto
from ..ejecutor import Ejecutor
from ..planificador import Planificador
from ..planificador.supervisor import PlanificadorNemotron
from . import verificar_tarea


class EstadoLaboratorio(TypedDict, total=False):
    id_ejecucion: str
    solicitud: dict[str, Any]
    tareas: list[dict[str, Any]]
    resultados: list[dict[str, Any]]
    verificaciones: list[dict[str, Any]]
    mensajes: list[str]
    indice: int
    lote_ids: list[str]
    lote_indices: list[int]
    reintentar: bool
    reintento_indice: int
    reintento_actual: str | None
    pendientes_reintento: list[int]
    reanudar_indice: int | None
    limite_monotonic: float
    concurrencia_maxima: int
    concurrencia_configurada: int


def construir_grafo(
    configuracion: Configuracion,
    registro: RegistroOperaciones,
    *,
    proveedor_llm: ProveedorChat | None = None,
    ejecutor_existente: Ejecutor | None = None,
    supervisor_existente: PlanificadorNemotron | None = None,
) -> Any:
    """Construye un grafo sin estado global; el lote concurrente está limitado a dos agentes."""
    planificador = Planificador(configuracion)
    ejecutor = ejecutor_existente or Ejecutor(configuracion, registro)
    supervisor = supervisor_existente
    if proveedor_llm is not None and supervisor is None:
        supervisor = PlanificadorNemotron(proveedor_llm, ejecutor, configuracion.max_tareas)

    def diagnosticar_error(error: Exception) -> dict[str, Any]:
        """Conserva tipo, errno, recurso y todos los marcos causales sin registrar datos de petición."""
        sanitizador = getattr(proveedor_llm, "sanitizar_diagnostico", None)

        def sanear(texto: str) -> str:
            if callable(sanitizador):
                return str(sanitizador(texto))[:1000]
            return redactar_texto(texto)[:1000]

        cadena: list[dict[str, Any]] = []
        actual: BaseException | None = error
        vistos: set[int] = set()
        while actual is not None and id(actual) not in vistos and len(cadena) < 8:
            vistos.add(id(actual))
            marcos = []
            for marco in traceback.extract_tb(actual.__traceback__):
                ruta = Path(marco.filename)
                try:
                    archivo = ruta.relative_to(configuracion.raiz).as_posix()
                except ValueError:
                    archivo = f"[externo]/{ruta.name}"
                marcos.append({"archivo": archivo, "linea": marco.lineno, "funcion": marco.name})
            recurso = getattr(actual, "filename", None)
            recurso_nombre = Path(recurso).name if isinstance(recurso, str) and recurso else None
            cadena.append(
                {
                    "tipo": type(actual).__name__,
                    "errno": getattr(actual, "errno", None),
                    "mensaje_sanitizado": sanear(str(actual)),
                    "recurso": recurso_nombre,
                    "marcos": marcos,
                }
            )
            actual = actual.__cause__ or actual.__context__
        principal = cadena[0]
        return {
            "tipo_error": principal["tipo"],
            "errno": principal["errno"],
            "recurso": principal["recurso"],
            "mensaje_sanitizado": principal["mensaje_sanitizado"],
            "cadena_excepciones": cadena,
        }

    def registrar_error_planificacion(error: Exception, fase: str, id_ejecucion: str | None) -> bool:
        try:
            registro.registrar(
                {
                    "evento": "error_planificacion",
                    "fecha_utc": datetime.now(UTC).isoformat(),
                    "id_ejecucion": id_ejecucion,
                    "pid": os.getpid(),
                    "hilo": threading.get_ident(),
                    "fase": fase,
                    **diagnosticar_error(error),
                }
            )
        except Exception:
            return False
        return True

    def planificar(estado: EstadoLaboratorio) -> EstadoLaboratorio:
        tareas_actuales = list(estado.get("tareas", []))
        mensajes = list(estado.get("mensajes", []))
        if estado.get("reintentar"):
            indice = estado.get("reintento_indice", estado.get("indice", 0))
            if indice >= len(tareas_actuales):
                return {"reintentar": False, "indice": len(tareas_actuales)}
            tarea = Tarea.model_validate(tareas_actuales[indice])
            resultados = estado.get("resultados", [])
            resultado_crudo = next(
                (elemento for elemento in reversed(resultados) if elemento.get("tarea_id") == tarea.id), None
            )
            verificaciones = estado.get("verificaciones", [])
            verificacion: dict[str, Any] = next(
                (item for item in reversed(verificaciones) if item.get("tarea") == tarea.id), {}
            )
            motivo = str(verificacion.get("motivo", "El verificador rechazó el intento anterior."))
            if resultado_crudo is None:
                return {"reintentar": False, "indice": indice + 1}
            resultado = ResultadoAgente.model_validate(resultado_crudo)
            try:
                if supervisor is not None:
                    tarea_actualizada = supervisor.replanificar(
                        Solicitud.model_validate(estado["solicitud"]), tarea, resultado, motivo
                    )
                else:
                    tarea_actualizada = tarea.model_copy(
                        update={
                            "intento": tarea.intento + 1,
                            "razon_replanificacion": "El Verifier detectó un fallo; reintento limitado.",
                        }
                    )
            except Exception as error:
                if not registrar_error_planificacion(
                    error,
                    "replanificacion_supervisada" if supervisor is not None else "replanificacion_local",
                    estado.get("id_ejecucion"),
                ):
                    mensajes.append("No se pudo persistir el diagnóstico técnico de la replanificación.")
                mensajes.append(f"No se pudo replanificar {tarea.id}: {type(error).__name__}.")
                return {"indice": indice + 1, "mensajes": mensajes, "reintentar": False}
            tareas_actuales[indice] = tarea_actualizada.model_dump(mode="json")
            mensajes.append(f"Replanificación: intento {tarea_actualizada.intento} de {tarea.id}.")
            return {
                "tareas": tareas_actuales,
                "mensajes": mensajes,
                "indice": indice,
                "reintentar": False,
                "reintento_actual": tarea.id,
                "lote_ids": [],
                "lote_indices": [],
            }

        solicitud = Solicitud.model_validate(estado["solicitud"])
        try:
            tareas, nuevos_mensajes = (
                supervisor.planificar(solicitud) if supervisor is not None else planificador.planificar(solicitud)
            )
        except Exception as error:
            fase = "planificacion_supervisada" if supervisor is not None else "planificacion_local"
            if not registrar_error_planificacion(error, fase, estado.get("id_ejecucion")):
                # La falla de observabilidad no debe sustituir la excepción que detuvo el plan.
                mensajes.append("No se pudo persistir el diagnóstico técnico de la planificación.")
            resultados = list(estado.get("resultados", []))
            resultados.append(
                ResultadoAgente(
                    agente="planificador",
                    estado=EstadoResultado.ERROR,
                    resumen=f"La planificación supervisada falló: {type(error).__name__}.",
                ).model_dump(mode="json")
            )
            mensajes.append("Nemotron no produjo un plan validable; no se ejecutó ninguna herramienta.")
            return {"tareas": [], "resultados": resultados, "mensajes": mensajes, "indice": 0}
        return {
            "tareas": [tarea.model_dump(mode="json") for tarea in tareas],
            "mensajes": mensajes + nuevos_mensajes,
            "indice": 0,
            "reintentar": False,
            "lote_ids": [],
            "lote_indices": [],
            "reintento_actual": None,
            "pendientes_reintento": [],
            "reanudar_indice": None,
        }

    def ejecutar(estado: EstadoLaboratorio) -> EstadoLaboratorio:
        tareas_crudas = estado.get("tareas", [])
        indice = estado.get("indice", 0)
        if indice >= len(tareas_crudas):
            return {}
        tareas = [Tarea.model_validate(tarea) for tarea in tareas_crudas]
        resultados_anteriores = list(estado.get("resultados", []))
        verificaciones = list(estado.get("verificaciones", []))
        verificados: dict[tuple[str, int], bool] = {
            (str(item.get("tarea")), int(item.get("intento", 1))): bool(item.get("valido"))
            for item in verificaciones
        }
        solicitud = Solicitud.model_validate(estado["solicitud"])
        limite = estado["limite_monotonic"]
        lote: list[tuple[int, Tarea]] = []
        resultados_sinteticos: list[ResultadoAgente] = []
        reintento_actual = estado.get("reintento_actual")

        if reintento_actual is not None:
            tarea = tareas[indice]
            lote = [(indice, tarea)]
        else:
            cursor = indice
            while cursor < len(tareas):
                tarea = tareas[cursor]
                if verificados.get((tarea.id, tarea.intento)) is True:
                    cursor += 1
                    continue
                dependencias = [
                    verificados.get((dependencia, max(
                        (int(item.get("intento", 1)) for item in verificaciones if item.get("tarea") == dependencia),
                        default=1,
                    )))
                    for dependencia in tarea.dependencias
                ]
                if any(valor is None for valor in dependencias):
                    break
                if any(valor is False for valor in dependencias):
                    resultados_sinteticos.append(
                        ResultadoAgente(
                            agente=tarea.agente,
                            tarea_id=tarea.id,
                            estado=EstadoResultado.NO_DISPONIBLE,
                            resumen="No ejecutada porque una dependencia no superó la verificación.",
                        )
                    )
                else:
                    lote.append((cursor, tarea))
                cursor += 1
            if not lote and not resultados_sinteticos:
                return {"indice": min(cursor + 1, len(tareas))}

        nuevos: dict[int, ResultadoAgente] = {}
        for resultado in resultados_sinteticos:
            tarea = next(t for t in tareas if t.id == resultado.tarea_id)
            nuevos[next(i for i, candidate in enumerate(tareas) if candidate.id == tarea.id)] = resultado
        if lote:
            capacidad_cpu = max(1, min(configuracion.max_agentes_concurrentes, os.cpu_count() or 1))
            estadistica = {"activas": 0, "maximas": 0}
            bloqueo_estadistica = threading.Lock()

            def ejecutar_contabilizado(tarea: Tarea) -> ResultadoAgente:
                with bloqueo_estadistica:
                    estadistica["activas"] += 1
                    estadistica["maximas"] = max(estadistica["maximas"], estadistica["activas"])
                try:
                    return ejecutor.ejecutar(tarea, solicitud, limite)
                finally:
                    with bloqueo_estadistica:
                        estadistica["activas"] -= 1

            maximo_hilos_lote = min(capacidad_cpu, len(lote))
            with ThreadPoolExecutor(
                max_workers=maximo_hilos_lote, thread_name_prefix="nexus-agente"
            ) as grupo:
                futuros = {
                    grupo.submit(ejecutar_contabilizado, tarea): indice_tarea
                    for indice_tarea, tarea in lote
                }
                for futuro, indice_tarea in futuros.items():
                    nuevos[indice_tarea] = futuro.result()
        ordenados = [nuevos[indice_tarea] for indice_tarea in sorted(nuevos)]
        ids_lote = [resultado.tarea_id or "" for resultado in ordenados]
        indices_lote = sorted(nuevos)
        return {
            "resultados": resultados_anteriores + [resultado.model_dump(mode="json") for resultado in ordenados],
            "lote_ids": ids_lote,
            "lote_indices": indices_lote,
            "concurrencia_maxima": max(
                estado.get("concurrencia_maxima", 1),
                estadistica["maximas"] if lote else 1,
            ),
            "concurrencia_configurada": max(
                estado.get("concurrencia_configurada", 1),
                min(configuracion.max_agentes_concurrentes, os.cpu_count() or 1),
            ),
        }

    def verificar(estado: EstadoLaboratorio) -> EstadoLaboratorio:
        tareas = [Tarea.model_validate(item) for item in estado.get("tareas", [])]
        indices = estado.get("lote_indices", [])
        if not indices:
            return {"indice": min(estado.get("indice", 0) + 1, len(tareas)), "reintentar": False}
        resultados = list(estado.get("resultados", []))
        verificaciones = list(estado.get("verificaciones", []))
        nuevas_verificaciones: list[dict[str, Any]] = []
        reintentables: list[int] = []
        ultimo_por_indice: dict[int, ResultadoAgente] = {}
        for indice in indices:
            tarea = tareas[indice]
            bruto = next((item for item in reversed(resultados) if item.get("tarea_id") == tarea.id), None)
            if bruto is None:
                valido, motivo = False, "La tarea no emitió un resultado estructurado."
                resultado = ResultadoAgente(
                    agente=tarea.agente,
                    tarea_id=tarea.id,
                    estado=EstadoResultado.ERROR,
                    resumen=motivo,
                )
            else:
                resultado = ResultadoAgente.model_validate(bruto)
                valido, motivo = verificar_tarea(tarea, resultado)
            if resultado.estado == EstadoResultado.NO_DISPONIBLE:
                valido = False
                motivo = "La tarea se omitió porque una dependencia o entrada no está disponible."
            ultimo_por_indice[indice] = resultado
            nueva = {"tarea": tarea.id, "intento": tarea.intento, "valido": valido, "motivo": motivo}
            nuevas_verificaciones.append(nueva)
            if (
                not valido
                and resultado.estado != EstadoResultado.NO_DISPONIBLE
                and tarea.intento < configuracion.max_intentos
            ):
                reintentables.append(indice)

        verificaciones.extend(nuevas_verificaciones)
        mensajes = list(estado.get("mensajes", []))
        indice_reanudar = estado.get("reanudar_indice")
        if indice_reanudar is None:
            indice_reanudar = max(indices) + 1
        pendientes = list(estado.get("pendientes_reintento", []))
        reintento_actual = estado.get("reintento_actual")
        if reintentables:
            elegido = reintentables[0]
            pendientes = reintentables[1:] + pendientes
            return {
                "verificaciones": verificaciones,
                "mensajes": mensajes,
                "reintentar": True,
                "reintento_indice": elegido,
                "pendientes_reintento": pendientes,
                "reanudar_indice": indice_reanudar,
            }
        if reintento_actual is not None and pendientes:
            elegido = pendientes.pop(0)
            return {
                "verificaciones": verificaciones,
                "mensajes": mensajes,
                "reintentar": True,
                "reintento_indice": elegido,
                "pendientes_reintento": pendientes,
                "reanudar_indice": indice_reanudar,
                "reintento_actual": None,
            }
        if reintento_actual is not None:
            for indice_revisado in indices:
                resultado = ultimo_por_indice[indice_revisado]
                tarea = tareas[indice_revisado]
                if resultado.estado == EstadoResultado.ERROR:
                    mensajes.append(f"La tarea {tarea.id} agotó sus reintentos.")
            return {
                "verificaciones": verificaciones,
                "mensajes": mensajes,
                "indice": indice_reanudar,
                "reintentar": False,
                "reanudar_indice": None,
                "reintento_actual": None,
                "pendientes_reintento": [],
            }
        return {
            "verificaciones": verificaciones,
            "mensajes": mensajes,
            "indice": indice_reanudar,
            "reintentar": False,
            "reanudar_indice": None,
            "pendientes_reintento": [],
        }

    def decidir(estado: EstadoLaboratorio) -> str:
        if estado.get("reintentar"):
            return "reintentar"
        if estado.get("indice", 0) >= len(estado.get("tareas", [])):
            return "fin"
        return "continuar"

    grafo = StateGraph(EstadoLaboratorio)
    grafo.add_node("planificador", cast(Any, planificar))
    grafo.add_node("ejecutor", cast(Any, ejecutar))
    grafo.add_node("verificador", cast(Any, verificar))
    grafo.set_entry_point("planificador")
    grafo.add_edge("planificador", "ejecutor")
    grafo.add_edge("ejecutor", "verificador")
    grafo.add_conditional_edges(
        "verificador",
        decidir,
        {"reintentar": "planificador", "continuar": "ejecutor", "fin": END},
    )
    return grafo.compile()
