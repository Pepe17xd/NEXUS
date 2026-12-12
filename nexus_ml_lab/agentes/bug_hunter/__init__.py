"""Auditoría estática y de calidad de datos con hallazgos basados en evidencia."""

from __future__ import annotations

import ast
import importlib.metadata
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from packaging.requirements import Requirement

from ...configuracion import Configuracion
from ...datos import leer_csv_seguro
from ...modelos import EstadoResultado, Evidencia, Hallazgo, ResultadoAgente
from ...seguridad import redactar_texto


def _extracto_archivo(ruta: Path, linea: int, raiz: Path) -> Evidencia:
    try:
        texto = ruta.read_text(encoding="utf-8", errors="replace").splitlines()
        contenido = texto[linea - 1].strip() if 0 < linea <= len(texto) else ""
    except OSError:
        contenido = "No fue posible leer el extracto."
    contenido = redactar_texto(contenido)[:800]
    return Evidencia(
        fuente=str(ruta.relative_to(raiz)),
        linea_inicio=max(1, linea),
        linea_fin=max(1, linea),
        extracto=contenido or "Se detectó una condición estructural en este archivo.",
    )


def _archivos_python(configuracion: Configuracion, ruta: str | None) -> list[Path]:
    if ruta:
        objetivo = configuracion.ruta_confinada(ruta)
        return [objetivo] if objetivo.suffix == ".py" else []
    resultados: list[Path] = []
    for carpeta, directorios, archivos in __import__("os").walk(configuracion.raiz):
        directorios[:] = sorted(
            nombre
            for nombre in directorios
            if nombre not in {".git", ".venv", ".aws", ".codex", ".agents", ".nexus_ml_lab", "__pycache__"}
        )
        for nombre in sorted(archivos):
            if nombre.endswith(".py"):
                archivo = Path(carpeta) / nombre
                if not archivo.is_symlink() and archivo.stat().st_size <= configuracion.max_bytes_archivo:
                    resultados.append(archivo)
                    if len(resultados) >= configuracion.max_archivos:
                        return resultados
    return resultados


class _Detector(ast.NodeVisitor):
    """Detecta patrones revisables; no declara que todo uso sea una vulnerabilidad."""

    def __init__(self, ruta: Path, raiz: Path) -> None:
        self.ruta = ruta
        self.raiz = raiz
        self.hallazgos: list[Hallazgo] = []
        self._handlers_chmod_tolerable: set[int] = set()

    def _agregar(self, nodo: ast.AST, codigo: str, titulo: str, severidad: str, detalle: str) -> None:
        linea = getattr(nodo, "lineno", 1)
        self.hallazgos.append(
            Hallazgo(
                codigo=codigo,
                severidad=severidad,
                titulo=titulo,
                detalle=detalle,
                evidencias=[_extracto_archivo(self.ruta, linea, self.raiz)],
            )
        )

    def visit_Call(self, nodo: ast.Call) -> None:
        nombre = nodo.func.id if isinstance(nodo.func, ast.Name) else ""
        if nombre in {"eval", "exec"}:
            self._agregar(
                nodo,
                "PY_EVAL_EXEC",
                f"Uso de {nombre}()",
                "alta",
                "La evaluación dinámica puede ejecutar entradas no confiables.",
            )
        if nombre in {"pickle", "loads"} or (
            isinstance(nodo.func, ast.Attribute)
            and nodo.func.attr in {"load", "loads"}
            and isinstance(nodo.func.value, ast.Name)
            and nodo.func.value.id == "pickle"
        ):
            self._agregar(
                nodo,
                "PY_PICKLE",
                "Deserialización pickle",
                "alta",
                "pickle puede ejecutar código al cargar datos manipulados.",
            )
        if isinstance(nodo.func, ast.Attribute) and nodo.func.attr in {"run", "Popen", "call"}:
            shell = any(
                palabra.arg == "shell" and isinstance(palabra.value, ast.Constant) and palabra.value.value is True
                for palabra in nodo.keywords
            )
            if shell:
                self._agregar(
                    nodo,
                    "PY_SHELL_TRUE",
                    "Comando con shell=True",
                    "alta",
                    "Revise la composición y el origen de cada argumento del comando.",
                )
        self.generic_visit(nodo)

    def visit_BinOp(self, nodo: ast.BinOp) -> None:
        division = isinstance(nodo.op, (ast.Div, ast.FloorDiv, ast.Mod))
        literal_cero = (
            isinstance(nodo.right, ast.Constant)
            and isinstance(nodo.right.value, (int, float))
            and not isinstance(nodo.right.value, bool)
            and nodo.right.value == 0
        )
        if division and literal_cero:
            self._agregar(
                nodo,
                "PY_DIVISION_CERO",
                "División por cero literal",
                "alta",
                "La operación divide o calcula módulo usando un denominador constante igual a cero.",
            )
        self.generic_visit(nodo)

    def visit_Compare(self, nodo: ast.Compare) -> None:
        operandos = [nodo.left, *nodo.comparators]

        def es_nan(expresion: ast.expr) -> bool:
            if isinstance(expresion, ast.Name):
                return expresion.id.lower() == "nan"
            return (
                isinstance(expresion, ast.Attribute)
                and expresion.attr.lower() == "nan"
                and isinstance(expresion.value, ast.Name)
                and expresion.value.id.lower() in {"np", "numpy", "math"}
            )

        if any(isinstance(op, (ast.Eq, ast.NotEq)) for op in nodo.ops) and any(
            es_nan(expresion) for expresion in operandos
        ):
            self._agregar(
                nodo,
                "PY_COMPARACION_NAN",
                "Comparación directa con NaN",
                "media",
                "NaN no se compara como un valor ordinario; use isna/isnan para detectar ausencias.",
            )
        self.generic_visit(nodo)

    def visit_Try(self, nodo: ast.Try) -> None:
        """No marca el fallback preciso de chmod privado solicitado al crear directorios."""
        llamadas = [
            sentencia.value
            for sentencia in nodo.body
            if isinstance(sentencia, ast.Expr) and isinstance(sentencia.value, ast.Call)
        ]
        solo_chmod_privado = (
            len(llamadas) == len(nodo.body)
            and bool(llamadas)
            and not nodo.orelse
            and not nodo.finalbody
            and all(
                isinstance(llamada.func, ast.Attribute)
                and llamada.func.attr == "chmod"
                and isinstance(llamada.func.value, ast.Name)
                and llamada.func.value.id == "os"
                and len(llamada.args) >= 2
                and isinstance(llamada.args[1], ast.Constant)
                and llamada.args[1].value == 0o700
                for llamada in llamadas
            )
        )
        if solo_chmod_privado:
            self._handlers_chmod_tolerable.update(
                id(handler)
                for handler in nodo.handlers
                if isinstance(handler.type, ast.Name)
                and handler.type.id == "OSError"
                and len(handler.body) == 1
                and isinstance(handler.body[0], ast.Pass)
            )
        self.generic_visit(nodo)

    def visit_ExceptHandler(self, nodo: ast.ExceptHandler) -> None:
        if nodo.type is None:
            self._agregar(
                nodo,
                "PY_EXCEPT_AMPLIO",
                "Captura de todas las excepciones",
                "media",
                "Una cláusula except sin tipo puede ocultar fallos y errores de programación.",
            )
        if (
            len(nodo.body) == 1
            and isinstance(nodo.body[0], ast.Pass)
            and id(nodo) not in self._handlers_chmod_tolerable
        ):
            self._agregar(
                nodo,
                "PY_EXCEPT_PASS",
                "Excepción ignorada",
                "media",
                "La excepción se descarta sin registro ni recuperación visible.",
            )
        self.generic_visit(nodo)


def _auditar_dependencias(configuracion: Configuracion) -> list[Hallazgo]:
    hallazgos: list[Hallazgo] = []
    manifiestos: list[Path] = []
    candidatos = list(configuracion.raiz.glob("requirements*.txt"))
    carpeta_req = configuracion.raiz / "requirements"
    if carpeta_req.is_dir() and not carpeta_req.is_symlink():
        candidatos.extend(carpeta_req.glob("*.txt"))
    for candidato in sorted(candidatos)[: configuracion.max_archivos]:
        try:
            manifiestos.append(configuracion.ruta_confinada(candidato))
        except OSError, ValueError:
            continue
    dependencias: list[tuple[str, Path, int]] = []
    for archivo in manifiestos:
        try:
            for numero, contenido_linea in enumerate(archivo.read_text(encoding="utf-8").splitlines(), start=1):
                limpia = contenido_linea.strip()
                if limpia and not limpia.startswith(("#", "-", ".")):
                    dependencias.append((limpia, archivo, numero))
        except OSError:
            continue
    pyproject_candidato = configuracion.raiz / "pyproject.toml"
    try:
        pyproject = configuracion.ruta_confinada(pyproject_candidato)
    except OSError, ValueError:
        pyproject = None
    if pyproject is not None:
        try:
            proyecto = tomllib.loads(pyproject.read_text(encoding="utf-8"))
            for dependencia in proyecto.get("project", {}).get("dependencies", []):
                dependencias.append((str(dependencia), pyproject, 1))
        except OSError, tomllib.TOMLDecodeError:
            hallazgos.append(
                Hallazgo(
                    codigo="DEP_MANIFIESTO_INVALIDO",
                    severidad="alta",
                    titulo="pyproject.toml no se pudo interpretar",
                    detalle="Compruebe la sintaxis TOML del manifiesto.",
                    evidencias=[
                        Evidencia(
                            fuente="pyproject.toml",
                            linea_inicio=1,
                            extracto="Error al interpretar TOML.",
                        )
                    ],
                )
            )
    for especificacion, archivo, linea in dependencias:
        try:
            req = Requirement(especificacion)
        except Exception:
            hallazgos.append(
                Hallazgo(
                    codigo="DEP_ESPECIFICACION_INVALIDA",
                    severidad="media",
                    titulo="Especificación de dependencia no reconocida",
                    detalle=f"No se pudo interpretar la declaración {especificacion!r}.",
                    evidencias=[_extracto_archivo(archivo, linea, configuracion.raiz)],
                )
            )
            continue
        if req.marker and not req.marker.evaluate():
            continue
        try:
            version = importlib.metadata.version(req.name)
        except importlib.metadata.PackageNotFoundError:
            hallazgos.append(
                Hallazgo(
                    codigo="DEP_NO_INSTALADA",
                    severidad="media",
                    titulo=f"Dependencia no disponible: {req.name}",
                    detalle="La distribución declarada no aparece instalada en el entorno actual.",
                    evidencias=[_extracto_archivo(archivo, linea, configuracion.raiz)],
                )
            )
            continue
        if req.specifier and version not in req.specifier:
            hallazgos.append(
                Hallazgo(
                    codigo="DEP_VERSION_INCOMPATIBLE",
                    severidad="alta",
                    titulo=f"Versión instalada incompatible: {req.name} {version}",
                    detalle=f"El manifiesto requiere {req.specifier}; el entorno tiene {version}.",
                    evidencias=[_extracto_archivo(archivo, linea, configuracion.raiz)],
                )
            )
    return hallazgos


def auditar_dataframe(datos: pd.DataFrame, columna_objetivo: str | None = None) -> list[Hallazgo]:
    """Comprueba errores de calidad y señales explícitas de fuga en una tabla."""
    hallazgos: list[Hallazgo] = []
    if datos.empty:
        return [
            Hallazgo(
                codigo="DATOS_VACIOS",
                severidad="alta",
                titulo="Tabla vacía",
                detalle="No hay filas que analizar.",
            )
        ]
    duplicados = int(datos.duplicated().sum())
    if duplicados:
        hallazgos.append(
            Hallazgo(
                codigo="DATOS_DUPLICADOS",
                severidad="media",
                titulo="Filas duplicadas",
                detalle=f"{duplicados} filas ({duplicados / len(datos):.1%}) están duplicadas.",
                evidencias=[Evidencia(fuente="DataFrame", extracto=f"filas={len(datos)}, duplicados={duplicados}")],
            )
        )
    for columna in datos.columns:
        ausentes = int(datos[columna].isna().sum())
        if ausentes:
            hallazgos.append(
                Hallazgo(
                    codigo="DATOS_AUSENTES",
                    severidad="baja",
                    titulo=f"Valores ausentes en {columna}",
                    detalle=f"{ausentes} de {len(datos)} ({ausentes / len(datos):.1%}) valores son nulos.",
                    evidencias=[
                        Evidencia(
                            fuente="DataFrame",
                            extracto=f"columna={columna}, ausentes={ausentes}/{len(datos)}",
                        )
                    ],
                )
            )
        if datos[columna].nunique(dropna=False) <= 1:
            hallazgos.append(
                Hallazgo(
                    codigo="DATOS_CONSTANTES",
                    severidad="baja",
                    titulo=f"Columna constante: {columna}",
                    detalle="La columna no aporta variación observable.",
                    evidencias=[Evidencia(fuente="DataFrame", extracto=f"columna={columna}, valores_unicos<=1")],
                )
            )
        if pd.api.types.is_numeric_dtype(datos[columna]):
            valores = datos[columna].to_numpy(dtype=float, na_value=np.nan)
            infinitos = int(np.isinf(valores).sum())
            if infinitos:
                hallazgos.append(
                    Hallazgo(
                        codigo="DATOS_INFINITOS",
                        severidad="media",
                        titulo=f"Valores infinitos en {columna}",
                        detalle=f"Se encontraron {infinitos} valores infinitos.",
                        evidencias=[
                            Evidencia(
                                fuente="DataFrame",
                                extracto=f"columna={columna}, infinitos={infinitos}",
                            )
                        ],
                    )
                )
    if columna_objetivo and columna_objetivo in datos.columns:
        objetivo = datos[columna_objetivo]
        for columna in datos.columns:
            if columna == columna_objetivo:
                continue
            igual = datos[columna].equals(objetivo)
            correlacion_perfecta = False
            if pd.api.types.is_numeric_dtype(datos[columna]) and pd.api.types.is_numeric_dtype(objetivo):
                correlacion = datos[[columna, columna_objetivo]].corr().iloc[0, 1]
                correlacion_perfecta = bool(np.isfinite(correlacion) and abs(correlacion) >= 0.9999)
            if igual or correlacion_perfecta:
                hallazgos.append(
                    Hallazgo(
                        codigo="FUGA_COLUMNA_OBJETIVO",
                        severidad="alta",
                        titulo=f"Posible fuga del objetivo en {columna}",
                        detalle=(
                            f"La columna coincide con {columna_objetivo} o tiene correlación casi "
                            "perfecta; revise cómo se generó."
                        ),
                        evidencias=[
                            Evidencia(
                                fuente="DataFrame",
                                extracto=(
                                    f"columna={columna}, objetivo={columna_objetivo}, "
                                    f"coincidencia={igual}, correlacion_casi_perfecta={correlacion_perfecta}"
                                ),
                            )
                        ],
                    )
                )
    return hallazgos


def auditar(
    configuracion: Configuracion,
    ruta: str | None = None,
    datos: pd.DataFrame | None = None,
    columna_objetivo: str | None = None,
) -> ResultadoAgente:
    hallazgos: list[Hallazgo] = []
    archivos = _archivos_python(configuracion, ruta)
    revisados = 0
    for archivo in archivos:
        try:
            contenido = archivo.read_text(encoding="utf-8")
        except OSError, UnicodeError:
            continue
        revisados += 1
        try:
            arbol = ast.parse(contenido, filename=str(archivo))
        except SyntaxError as error:
            hallazgos.append(
                Hallazgo(
                    codigo="PY_SINTAXIS",
                    severidad="alta",
                    titulo=f"Error de sintaxis en {archivo.name}",
                    detalle=error.msg,
                    evidencias=[_extracto_archivo(archivo, error.lineno or 1, configuracion.raiz)],
                )
            )
            continue
        detector = _Detector(archivo, configuracion.raiz)
        detector.visit(arbol)
        hallazgos.extend(detector.hallazgos)
    hallazgos.extend(_auditar_dependencias(configuracion))
    if datos is not None:
        hallazgos.extend(auditar_dataframe(datos, columna_objetivo))
    return ResultadoAgente(
        agente="bug_hunter",
        estado=EstadoResultado.COMPLETADO,
        resumen=(
            f"Inspección estática de {revisados} archivos Python y manifiestos de dependencias; "
            f"{len(hallazgos)} hallazgos requieren revisión humana."
        ),
        hallazgos=hallazgos,
        evidencias=[evidencia for hallazgo in hallazgos for evidencia in hallazgo.evidencias][:100],
        metricas={"archivos_python_revisados": revisados, "hallazgos": len(hallazgos)},
    )


def herramienta_bug_hunter(
    configuracion: Configuracion,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def ejecutar(parametros: dict[str, Any]) -> dict[str, Any]:
        ruta = parametros.get("ruta")
        return auditar(configuracion, str(ruta) if ruta else None).model_dump(mode="json")

    return ejecutar


def herramienta_auditoria_datos(
    configuracion: Configuracion,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def ejecutar(parametros: dict[str, Any]) -> dict[str, Any]:
        ruta = parametros.get("csv")
        if not isinstance(ruta, str) or not ruta:
            raise ValueError("La auditoría de datos requiere una ruta CSV local.")
        datos = leer_csv_seguro(configuracion, ruta)
        objetivo = parametros.get("columna_objetivo")
        return ResultadoAgente(
            agente="bug_hunter",
            estado=EstadoResultado.COMPLETADO,
            resumen="Auditoría de procesamiento de datos completada con controles de calidad y fuga.",
            hallazgos=auditar_dataframe(datos, str(objetivo) if objetivo else None),
            metricas={"filas": int(len(datos)), "columnas": int(len(datos.columns))},
        ).model_dump(mode="json")

    return ejecutar
