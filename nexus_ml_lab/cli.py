"""Interfaz de línea de comandos en español."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from .agentes.ingeniero_ml.prediccion_csv import predecir_csv
from .agentes.orquestador import NexusMLLab
from .catalogo import AGENTES
from .configuracion import Configuracion
from .llm import ConfiguracionLLM, ProveedorNemotron
from .modelos import EstadoResultado, InformeEjecucion, Solicitud
from .seguridad import RegistroOperaciones, redactar


def _argumentos_comunes(subcomando: argparse.ArgumentParser) -> None:
    subcomando.add_argument("--raiz", type=Path, default=Path.cwd(), help="Directorio del proyecto permitido.")
    subcomando.add_argument(
        "--fuente",
        action="append",
        default=[],
        help="Documento local a consultar; puede repetirse.",
    )
    subcomando.add_argument("--csv", help="CSV local para auditorías de datos/adversariales.")
    subcomando.add_argument("--columna-objetivo", help="Columna objetivo para análisis de fuga.")
    subcomando.add_argument("--columna-grupo", help="Columna de grupos para disparity descriptiva.")
    subcomando.add_argument("--columna-tiempo", help="Columna temporal para análisis de series.")
    subcomando.add_argument("--columna-texto", help="Columna de texto para tareas NLP.")
    subcomando.add_argument("--directorio-imagenes", help="Directorio local con imágenes de un corpus CV.")
    subcomando.add_argument(
        "--aprobar",
        action="append",
        default=[],
        help="Identificador de herramienta sensible aprobado explícitamente.",
    )


def crear_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nexus",
        description="NEXUS ML LAB: herramientas multiagente acotadas y resultados verificables.",
    )
    comandos = parser.add_subparsers(dest="comando", required=True)

    ejecutar = comandos.add_parser("ejecutar", help="Planifica, ejecuta y verifica un objetivo.")
    ejecutar.add_argument("objetivo", help="Objetivo expresado en español.")
    _argumentos_comunes(ejecutar)

    investigar = comandos.add_parser("investigar", help="Busca evidencia en documentos locales.")
    investigar.add_argument("consulta", help="Consulta léxica para el corpus local.")
    _argumentos_comunes(investigar)

    auditar = comandos.add_parser("auditar-codigo", help="Audita AST Python y manifiestos del directorio raíz.")
    _argumentos_comunes(auditar)

    laboratorio = comandos.add_parser(
        "laboratorio-csv",
        help="Perfila, entrena, compara y audita modelos con un CSV local.",
    )
    _argumentos_comunes(laboratorio)
    laboratorio.add_argument(
        "--confirmar-problema",
        choices=("clasificacion_binaria", "clasificacion_multiclase", "regresion"),
        help="Confirma el tipo cuando el objetivo numérico sea ambiguo.",
    )
    laboratorio.add_argument(
        "--presupuesto-experimentos",
        type=int,
        default=5,
        choices=range(1, 25),
        metavar="1..24",
        help="Máximo de configuraciones candidatas que se compararán mediante validación cruzada.",
    )
    laboratorio.add_argument("--semilla", type=int, default=42, help="Semilla reproducible entre 0 y 2^31-1.")
    laboratorio.add_argument(
        "--presupuesto-segundos",
        type=float,
        default=30.0,
        help="Tiempo cooperativo máximo para entrenar y auditar (1 a 300 segundos).",
    )
    laboratorio.add_argument(
        "--max-agentes-concurrentes",
        type=int,
        choices=range(1, 5),
        default=2,
        metavar="1..4",
        help="Máximo de tareas independientes del grafo que se ejecutan a la vez.",
    )

    proyecto_csv = comandos.add_parser(
        "proyecto-csv",
        help="Desarrolla un proyecto CSV desde una instrucción, sin exigir que se elija el objetivo.",
    )
    _argumentos_comunes(proyecto_csv)
    proyecto_csv.add_argument(
        "--instruccion",
        type=Path,
        required=True,
        help="Archivo de texto local con el objetivo del proyecto en lenguaje natural.",
    )
    proyecto_csv.add_argument(
        "--presupuesto-experimentos",
        type=int,
        default=5,
        choices=range(1, 25),
        metavar="1..24",
        help="Número máximo de candidatos de modelo que se compararán.",
    )
    proyecto_csv.add_argument("--semilla", type=int, default=42, help="Semilla reproducible entre 0 y 2^31-1.")
    proyecto_csv.add_argument(
        "--confirmar-problema",
        choices=("clasificacion_binaria", "clasificacion_multiclase", "regresion"),
        help="Confirma manualmente el tipo si el perfil muestra una variable numérica ambigua.",
    )
    proyecto_csv.add_argument(
        "--supervisor-nvidia",
        action="store_true",
        help="Autoriza una solicitud a NVIDIA con objetivo y metadatos de columnas; no envía filas CSV.",
    )
    proyecto_csv.add_argument(
        "--presupuesto-segundos",
        type=float,
        default=30.0,
        help="Tiempo cooperativo máximo para el flujo (1 a 300 segundos).",
    )
    proyecto_csv.add_argument(
        "--max-agentes-concurrentes",
        type=int,
        choices=range(1, 5),
        default=2,
        metavar="1..4",
        help="Máximo de tareas independientes del grafo que se ejecutan a la vez.",
    )

    predecir = comandos.add_parser(
        "predecir-csv",
        help="Genera predicciones desde una entrega NEXUS íntegra y un CSV nuevo.",
    )
    predecir.add_argument("--raiz", type=Path, default=Path.cwd(), help="Raíz del proyecto permitido.")
    predecir.add_argument("--csv", required=True, help="CSV nuevo dentro del proyecto.")
    predecir.add_argument("--artefactos", required=True, help="Directorio de entrega NEXUS bajo resultados/.")
    predecir.add_argument("--salida", required=True, help="CSV de predicciones nuevo dentro del proyecto.")

    agentes = comandos.add_parser("agentes", help="Muestra los perfiles y el estado de sus capacidades.")
    agentes.add_argument("--solo-funcionales", action="store_true", help="Oculta perfiles aún no habilitados.")
    return parser


def _imprimir_informe(informe: InformeEjecucion) -> None:
    datos = redactar(informe.model_dump(mode="json"))
    print("Informe verificado de NEXUS ML LAB")
    print(json.dumps(datos, ensure_ascii=False, indent=2))


def main(argv: Sequence[str] | None = None) -> int:
    argumentos = crear_parser().parse_args(argv)
    if argumentos.comando == "agentes":
        fichas = [agente for agente in AGENTES if not argumentos.solo_funcionales or agente.estado == "funcional"]
        for agente in fichas:
            estado = "funcional" if agente.estado == "funcional" else "preparado (no ejecutable)"
            print(f"{agente.identificador}: {estado} — {agente.nombre}")
        return 0

    if argumentos.comando == "ejecutar":
        objetivo = argumentos.objetivo
    elif argumentos.comando == "investigar":
        objetivo = f"Investiga {argumentos.consulta}"
    elif argumentos.comando == "auditar-codigo":
        objetivo = "Audita código, errores y dependencias del espacio de trabajo"
    elif argumentos.comando == "laboratorio-csv":
        objetivo = "Ejecuta el laboratorio CSV completo de Machine Learning"
    elif argumentos.comando == "proyecto-csv":
        objetivo = "Desarrolla un proyecto de Machine Learning a partir de una instrucción y un CSV"
    elif argumentos.comando == "predecir-csv":
        objetivo = "Genera predicciones mediante una entrega verificada de NEXUS ML LAB"

    try:
        presupuesto_segundos = getattr(argumentos, "presupuesto_segundos", 30.0)
        if not 1 <= presupuesto_segundos <= 300:
            raise ValueError("--presupuesto-segundos debe estar entre 1 y 300.")
        semilla = getattr(argumentos, "semilla", 42)
        if not 0 <= semilla <= 2**31 - 1:
            raise ValueError("--semilla debe estar entre 0 y 2^31-1.")
        configuracion = Configuracion(
            raiz=argumentos.raiz,
            max_segundos=presupuesto_segundos,
            max_agentes_concurrentes=getattr(argumentos, "max_agentes_concurrentes", 2),
        )
        if argumentos.comando == "predecir-csv":
            resultado_prediccion = predecir_csv(
                configuracion,
                directorio_entrega=argumentos.artefactos,
                csv=argumentos.csv,
                salida=argumentos.salida,
            )
            print(json.dumps(resultado_prediccion, ensure_ascii=False, indent=2))
            return 0
        if argumentos.comando == "proyecto-csv":
            ruta_instruccion = configuracion.ruta_confinada(argumentos.instruccion)
            objetivo = ruta_instruccion.read_text(encoding="utf-8").strip()
            if len(objetivo) < 3:
                raise ValueError("El archivo de instrucción debe contener al menos 3 caracteres útiles.")
        solicitud = Solicitud(
            objetivo=objetivo,
            modo_autonomo=argumentos.comando == "proyecto-csv",
            fuentes=argumentos.fuente,
            csv=argumentos.csv,
            columna_objetivo=argumentos.columna_objetivo,
            columna_grupo=argumentos.columna_grupo,
            columna_tiempo=argumentos.columna_tiempo,
            columna_texto=argumentos.columna_texto,
            directorio_imagenes=argumentos.directorio_imagenes,
            confirmar_problema=getattr(argumentos, "confirmar_problema", None),
            presupuesto_experimentos=getattr(argumentos, "presupuesto_experimentos", 5),
            semilla=semilla,
            aprobaciones=argumentos.aprobar,
        )
        proveedor = None
        if argumentos.comando == "ejecutar" or (
            argumentos.comando == "proyecto-csv" and argumentos.supervisor_nvidia
        ):
            configuracion_llm = ConfiguracionLLM.desde_entorno(configuracion.raiz)
            requiere_nvidia = argumentos.comando == "proyecto-csv" and argumentos.supervisor_nvidia
            if requiere_nvidia and not configuracion_llm.habilitado:
                raise ValueError(
                    "--supervisor-nvidia requiere NEXUS_LLM_PROVIDER=nvidia y NVIDIA_API_KEY configurados."
                )
            if configuracion_llm.habilitado:
                print(
                    (
                        "Aviso de privacidad: la instrucción y metadatos estructurales de columnas se enviarán "
                        "a NVIDIA; no se enviarán filas ni valores del CSV."
                        if argumentos.comando == "proyecto-csv"
                        else "Aviso de privacidad: el objetivo y metadatos de tareas se enviarán a NVIDIA; "
                        "si hay resultados, también se enviará una síntesis de ellos."
                    ),
                    file=sys.stderr,
                )
                proveedor = ProveedorNemotron(
                    configuracion_llm,
                    registrar=RegistroOperaciones(configuracion).registrar,
                )
        try:
            informe = NexusMLLab(configuracion, proveedor_llm=proveedor).ejecutar(solicitud)
        finally:
            if proveedor is not None:
                proveedor.cerrar()
    except (OSError, PermissionError, ValueError) as error:
        print(f"Error de NEXUS ML LAB: {error}", file=sys.stderr)
        return 2
    _imprimir_informe(informe)
    if argumentos.comando == "proyecto-csv" and argumentos.supervisor_nvidia and any(
        resultado.agente == "planificador" and resultado.estado == EstadoResultado.ERROR
        for resultado in informe.resultados
    ):
        print("La supervisión NVIDIA falló; no se utilizó el planificador offline.", file=sys.stderr)
        return 3
    return 0
