"""Verificación de forma, estado, métricas y evidencia antes de cerrar tareas."""

from __future__ import annotations

import math

from ...modelos import EstadoResultado, ResultadoAgente, Tarea


def verificar_resultado(resultado: ResultadoAgente) -> tuple[bool, str]:
    if resultado.estado == EstadoResultado.ERROR:
        return False, "La herramienta reportó un error; se permite replanificar una vez."
    for hallazgo in resultado.hallazgos:
        if not hallazgo.evidencias:
            return False, f"El hallazgo {hallazgo.codigo} no tiene evidencia verificable."
    for clave, valor in resultado.metricas.items():
        if isinstance(valor, float) and not math.isfinite(valor):
            return False, f"La métrica {clave} no es finita."
    if resultado.estado == EstadoResultado.SIN_EVIDENCIA and resultado.hallazgos:
        return False, "El estado sin_evidencia no puede incluir hallazgos positivos."
    return True, "Resultado validado; los hallazgos incluyen evidencia y las métricas son finitas."


def verificar_tarea(tarea: Tarea, resultado: ResultadoAgente) -> tuple[bool, str]:
    """Comprueba que la salida corresponde a la tarea asignada y sus reglas de resultado."""
    if resultado.tarea_id != tarea.id:
        return False, "El resultado no corresponde al identificador de la tarea ejecutada."
    if resultado.agente != tarea.agente:
        return False, "El resultado se atribuye a un agente distinto del asignado a la tarea."
    return verificar_resultado(resultado)
