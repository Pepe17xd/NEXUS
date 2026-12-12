"""Q-learning tabular acotado en GridWorld determinista para pruebas reproducibles."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from ...configuracion import Configuracion
from ...modelos import EstadoResultado, Evidencia, ResultadoAgente

ACCIONES: tuple[tuple[int, int], ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))


def entrenar_q_learning(
    *,
    episodios: int = 300,
    tamanio_grilla: int = 5,
    pasos_maximos: int = 100,
    semilla: int = 42,
) -> ResultadoAgente:
    """Aprende una política tabular; limita estados, episodios y pasos."""
    if not 10 <= episodios <= 1000:
        raise ValueError("Los episodios deben estar entre 10 y 1000.")
    if not 2 <= tamanio_grilla <= 10:
        raise ValueError("El tamaño de grilla debe estar entre 2 y 10.")
    if not 1 <= pasos_maximos <= 500:
        raise ValueError("Los pasos máximos deben estar entre 1 y 500.")
    generador = np.random.default_rng(semilla)
    q = np.zeros((tamanio_grilla, tamanio_grilla, len(ACCIONES)), dtype=float)
    inicio = (0, 0)
    meta = (tamanio_grilla - 1, tamanio_grilla - 1)
    exitos: list[bool] = []
    pasos_exitosos: list[int] = []
    for episodio in range(episodios):
        estado = inicio
        epsilon = max(0.05, 0.9 * (1 - episodio / episodios))
        exito = False
        for paso in range(1, pasos_maximos + 1):
            if generador.random() < epsilon:
                accion = int(generador.integers(len(ACCIONES)))
            else:
                accion = int(np.argmax(q[estado]))
            movimiento = ACCIONES[accion]
            siguiente = (
                min(tamanio_grilla - 1, max(0, estado[0] + movimiento[0])),
                min(tamanio_grilla - 1, max(0, estado[1] + movimiento[1])),
            )
            terminado = siguiente == meta
            recompensa = 10.0 if terminado else -1.0
            mejor_futuro = 0.0 if terminado else float(np.max(q[siguiente]))
            q[estado][accion] += 0.2 * (recompensa + 0.95 * mejor_futuro - q[estado][accion])
            estado = siguiente
            if terminado:
                exito = True
                pasos_exitosos.append(paso)
                break
        exitos.append(exito)
    tramo = exitos[-min(100, episodios) :]
    tasa = float(np.mean(tramo))
    media_pasos = float(np.mean(pasos_exitosos[-100:])) if pasos_exitosos else None
    return ResultadoAgente(
        agente="especialista_reinforcement_learning",
        estado=EstadoResultado.COMPLETADO,
        resumen=(
            f"Q-learning completó {episodios} episodios en una grilla {tamanio_grilla}x{tamanio_grilla}; "
            f"tasa de éxito en el tramo final={tasa:.1%}. Entorno limitado a GridWorld interno."
        ),
        evidencias=[
            Evidencia(
                fuente="GridWorld local",
                extracto=(
                    f"estados={tamanio_grilla * tamanio_grilla}; acciones={len(ACCIONES)}; episodios={episodios}; "
                    f"semilla={semilla}; max_pasos={pasos_maximos}"
                ),
            )
        ],
        metricas={
            "episodios": episodios,
            "tasa_exito_ultimos_100": tasa,
            "pasos_promedio_episodios_exitosos": media_pasos,
            "tamanio_grilla": tamanio_grilla,
            "estados": tamanio_grilla * tamanio_grilla,
        },
    )


def herramienta_q_learning(_: Configuracion) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def ejecutar(parametros: dict[str, Any]) -> dict[str, Any]:
        return entrenar_q_learning(
            episodios=int(parametros.get("episodios", 300)),
            tamanio_grilla=int(parametros.get("tamanio_grilla", 5)),
            pasos_maximos=int(parametros.get("pasos_maximos", 100)),
            semilla=int(parametros.get("semilla", 42)),
        ).model_dump(mode="json")

    return ejecutar
