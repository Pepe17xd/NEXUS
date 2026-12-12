"""Revisión estática de mantenibilidad con hallazgos ligados a líneas reales."""

from __future__ import annotations

import ast
import os
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ...configuracion import DIRECTORIOS_IGNORADOS, Configuracion
from ...modelos import EstadoResultado, Evidencia, Hallazgo, ResultadoAgente
from ...seguridad import redactar_texto

if TYPE_CHECKING:
    from ..ingeniero_ml.laboratorio_csv import ContextoLaboratorioCSV


class _ConteoComplejidad(ast.NodeVisitor):
    def __init__(self) -> None:
        self.ramas = 0

    def visit_FunctionDef(self, nodo: ast.FunctionDef) -> None:
        return

    def visit_AsyncFunctionDef(self, nodo: ast.AsyncFunctionDef) -> None:
        return

    def generic_visit(self, nodo: ast.AST) -> None:
        if isinstance(nodo, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.With, ast.BoolOp, ast.Match)):
            self.ramas += 1
        super().generic_visit(nodo)


def _linea(codigo: list[str], numero: int) -> str:
    if 1 <= numero <= len(codigo):
        return redactar_texto(codigo[numero - 1].strip())[:160]
    return "línea no disponible"


def revisar_mantenibilidad(configuracion: Configuracion) -> ResultadoAgente:
    """Revisa tamaño, documentación y complejidad aproximada; no ejecuta código."""
    hallazgos: list[Hallazgo] = []
    archivos_revisados = 0
    for carpeta, directorios, archivos in os.walk(configuracion.raiz, followlinks=False):
        directorios[:] = sorted(
            nombre
            for nombre in directorios
            if nombre not in DIRECTORIOS_IGNORADOS and not (Path(carpeta) / nombre).is_symlink()
        )
        for nombre in sorted(archivos):
            if not nombre.endswith(".py"):
                continue
            ruta_sin_resolver = Path(carpeta) / nombre
            if ruta_sin_resolver.is_symlink():
                continue
            try:
                ruta = configuracion.ruta_confinada(ruta_sin_resolver)
                contenido = ruta.read_text(encoding="utf-8")
            except (OSError, UnicodeError, PermissionError, ValueError):
                continue
            archivos_revisados += 1
            lineas = contenido.splitlines()
            try:
                modulo = ast.parse(contenido, filename=str(ruta))
            except SyntaxError as error:
                numero = error.lineno or 1
                hallazgos.append(
                    Hallazgo(
                        codigo="REV_SINTAXIS",
                        severidad="alta",
                        titulo="No se pudo analizar el módulo Python",
                        detalle="La revisión estática no puede inspeccionar el módulo hasta corregir su sintaxis.",
                        evidencias=[
                            Evidencia(
                                fuente=str(ruta.relative_to(configuracion.raiz)),
                                linea_inicio=numero,
                                extracto=f"línea={numero}; {redactar_texto(_linea(lineas, numero))}",
                            )
                        ],
                    )
                )
                continue
            for nodo in ast.walk(modulo):
                if not isinstance(nodo, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if nodo.name.startswith("_"):
                    continue
                decoracion = nodo.decorator_list[0].lineno if nodo.decorator_list else nodo.lineno
                evidencia = Evidencia(
                    fuente=str(ruta.relative_to(configuracion.raiz)),
                    linea_inicio=nodo.lineno,
                    linea_fin=getattr(nodo, "end_lineno", nodo.lineno),
                    extracto=f"{nodo.name}: {redactar_texto(_linea(lineas, nodo.lineno))}",
                )
                if ast.get_docstring(nodo) is None:
                    hallazgos.append(
                        Hallazgo(
                            codigo="REV_SIN_DOCSTRING_PUBLICA",
                            severidad="informativa",
                            titulo=f"Símbolo público sin docstring: {nodo.name}",
                            detalle="Añada una descripción breve del contrato, los límites y los errores esperados.",
                            evidencias=[evidencia.model_copy(update={"linea_inicio": decoracion})],
                        )
                    )
                if isinstance(nodo, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    longitud = (getattr(nodo, "end_lineno", nodo.lineno) - nodo.lineno) + 1
                    conteo = _ConteoComplejidad()
                    for instruccion in nodo.body:
                        conteo.visit(instruccion)
                    if longitud > 80:
                        hallazgos.append(
                            Hallazgo(
                                codigo="REV_FUNCION_LARGA",
                                severidad="baja",
                                titulo=f"Función larga: {nodo.name}",
                                detalle=(
                                    f"La función ocupa {longitud} líneas; valore separar operaciones "
                                    "con contratos propios."
                                ),
                                evidencias=[evidencia],
                            )
                        )
                    if conteo.ramas > 12:
                        hallazgos.append(
                            Hallazgo(
                                codigo="REV_COMPLEJIDAD_ESTRUCTURAL",
                                severidad="informativa",
                                titulo=f"Función con muchas ramas: {nodo.name}",
                                detalle=f"Se observaron {conteo.ramas} estructuras de decisión/iteración.",
                                evidencias=[evidencia],
                            )
                        )
    if not archivos_revisados:
        return ResultadoAgente(
            agente="revisor_codigo",
            estado=EstadoResultado.SIN_EVIDENCIA,
            resumen="No se encontraron módulos Python legibles dentro del proyecto.",
        )
    return ResultadoAgente(
        agente="revisor_codigo",
        estado=EstadoResultado.COMPLETADO,
        resumen=(
            f"Revisión estática de mantenibilidad en {archivos_revisados} módulos Python; "
            f"se generaron {len(hallazgos)} observaciones. No se ejecutó código."
        ),
        hallazgos=hallazgos[:200],
        evidencias=[evidencia for hallazgo in hallazgos[:100] for evidencia in hallazgo.evidencias],
        metricas={"archivos_revisados": archivos_revisados, "observaciones": len(hallazgos)},
    )


def herramienta_revisar_codigo(configuracion: Configuracion) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def ejecutar(_: dict[str, Any]) -> dict[str, Any]:
        return revisar_mantenibilidad(configuracion).model_dump(mode="json")

    return ejecutar


def herramienta_revisar_codigo_csv(
    contexto: ContextoLaboratorioCSV,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Revisa sin ejecutar el script estático que reproduce el experimento CSV."""

    def ejecutar(_: dict[str, Any]) -> dict[str, Any]:
        sesion = contexto.sesion
        codigo = sesion.codigo_reproducible if sesion is not None else None
        if not codigo:
            raise ValueError("No existe código reproducible asociado al experimento.")
        hallazgos: list[Hallazgo] = []
        try:
            modulo = ast.parse(codigo, filename="reproducir.py")
        except SyntaxError as error:
            numero = error.lineno or 1
            hallazgos.append(
                Hallazgo(
                    codigo="REV_CODIGO_REPRODUCIBLE_SINTAXIS",
                    severidad="critica",
                    titulo="El código reproducible contiene un error de sintaxis",
                    detalle=str(error)[:1000],
                    evidencias=[Evidencia(fuente="reproducir.py", linea_inicio=numero, extracto="sintaxis no válida")],
                )
            )
            modulo = ast.Module(body=[], type_ignores=[])
        modulos_prohibidos = {"os", "subprocess", "socket", "requests", "httpx", "urllib", "pickle"}
        llamadas_prohibidas = {"eval", "exec", "compile", "system", "popen", "Popen", "run"}
        imports: set[str] = set()
        lineas_prohibidas: list[tuple[int, str]] = []
        for nodo in ast.walk(modulo):
            if isinstance(nodo, ast.Import):
                imports.update(alias.name.split(".")[0] for alias in nodo.names)
            elif isinstance(nodo, ast.ImportFrom) and nodo.module:
                imports.add(nodo.module.split(".")[0])
            elif isinstance(nodo, ast.Call):
                nombre = nodo.func.id if isinstance(nodo.func, ast.Name) else (
                    nodo.func.attr if isinstance(nodo.func, ast.Attribute) else ""
                )
                if nombre in llamadas_prohibidas:
                    lineas_prohibidas.append((nodo.lineno, nombre))
        if imports & modulos_prohibidos:
            lineas_prohibidas.append((1, f"importaciones prohibidas: {sorted(imports & modulos_prohibidos)}"))
        if lineas_prohibidas:
            hallazgos.append(
                Hallazgo(
                    codigo="REV_CODIGO_REPRODUCIBLE_OPERACION_NO_PERMITIDA",
                    severidad="critica",
                    titulo="El script solicita una operación fuera de la lista permitida",
                    detalle="; ".join(f"línea {linea}: {nombre}" for linea, nombre in lineas_prohibidas)[:1500],
                    evidencias=[
                        Evidencia(
                            fuente="reproducir.py",
                            linea_inicio=linea,
                            extracto=f"operación estática detectada: {nombre}",
                        )
                        for linea, nombre in lineas_prohibidas[:20]
                    ],
                )
            )
        importaciones_esperadas = {"argparse", "hashlib", "joblib", "numpy", "pandas", "sklearn"}
        faltantes = sorted(importaciones_esperadas - imports)
        if faltantes:
            hallazgos.append(
                Hallazgo(
                    codigo="REV_CODIGO_REPRODUCIBLE_INCOMPLETO",
                    severidad="alta",
                    titulo="El script no contiene las dependencias esperadas",
                    detalle=f"Faltan importaciones: {faltantes}.",
                    evidencias=[
                        Evidencia(fuente="reproducir.py", extracto=f"importaciones_detectadas={sorted(imports)}")
                    ],
                )
            )
        aprobado = not hallazgos
        contexto.guardar_auditoria(
            "revisor_codigo",
            {
                "agente": "revisor_codigo",
                "estado": "aprobado" if aprobado else "rechazado",
                "metodo": "AST estático; no ejecuta el script",
                "hallazgos": [hallazgo.model_dump(mode="json") for hallazgo in hallazgos],
            },
        )
        return ResultadoAgente(
            agente="revisor_codigo",
            estado=EstadoResultado.COMPLETADO if aprobado else EstadoResultado.ERROR,
            resumen=(
                "El código reproducible pasó la inspección AST de permisos e importaciones."
                if aprobado
                else "La inspección AST encontró operaciones no permitidas o código incompleto."
            ),
            hallazgos=hallazgos,
            evidencias=[
                Evidencia(
                    fuente="reproducir.py",
                    extracto=f"líneas={len(codigo.splitlines())}; importaciones={sorted(imports)}; ejecución=False",
                )
            ],
            metricas={"lineas_codigo": len(codigo.splitlines()), "aprobado_ast": aprobado},
        ).model_dump(mode="json")

    return ejecutar
