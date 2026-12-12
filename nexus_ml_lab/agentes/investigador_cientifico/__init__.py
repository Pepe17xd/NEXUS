"""Investigación local reproducible sobre documentos del espacio de trabajo."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ...configuracion import EXTENSIONES_DOCUMENTO, NOMBRES_SENSIBLES, Configuracion
from ...modelos import EstadoResultado, Evidencia, Hallazgo, ResultadoAgente
from ...seguridad import redactar_texto

_IGNORAR = {
    "de",
    "la",
    "el",
    "en",
    "y",
    "a",
    "los",
    "las",
    "un",
    "una",
    "por",
    "para",
    "con",
    "que",
    "del",
    "se",
    "es",
    "al",
    "the",
    "and",
    "of",
    "to",
    "in",
    "for",
    "on",
}


def _tokens(texto: str) -> list[str]:
    normal = unicodedata.normalize("NFKD", texto.lower())
    plano = "".join(caracter for caracter in normal if not unicodedata.combining(caracter))
    return [token for token in re.findall(r"[a-z0-9_]{3,}", plano) if token not in _IGNORAR]


def _archivos_documentales(configuracion: Configuracion) -> list[Path]:
    encontrados: list[Path] = []
    for carpeta, directorios, archivos in __import__("os").walk(configuracion.raiz):
        directorios[:] = sorted(
            directorio
            for directorio in directorios
            if directorio not in {".git", ".venv", ".aws", ".codex", ".agents", ".nexus_ml_lab", "__pycache__"}
        )
        for nombre in sorted(archivos):
            candidato = Path(carpeta) / nombre
            if candidato.suffix.lower() not in EXTENSIONES_DOCUMENTO:
                continue
            if candidato.is_symlink() or candidato.stat().st_size > configuracion.max_bytes_archivo:
                continue
            if nombre.lower() in NOMBRES_SENSIBLES or nombre.lower().startswith(".env"):
                continue
            encontrados.append(candidato)
            if len(encontrados) >= configuracion.max_archivos:
                return encontrados
    return encontrados


def investigar(
    consulta: str,
    configuracion: Configuracion,
    fuentes: list[str] | None = None,
) -> ResultadoAgente:
    """Busca coincidencias textuales y devuelve extractos citables, sin inventar fuentes."""
    consultas = set(_tokens(consulta))
    if not consultas:
        return ResultadoAgente(
            agente="investigador_cientifico",
            estado=EstadoResultado.SIN_EVIDENCIA,
            resumen="La consulta no contiene términos que permitan buscar en el corpus local.",
        )
    rutas = (
        [configuracion.ruta_confinada(ruta) for ruta in fuentes] if fuentes else _archivos_documentales(configuracion)
    )
    candidatos: list[tuple[float, Path, int, str]] = []
    errores: list[str] = []
    for ruta in rutas:
        if ruta.suffix.lower() not in EXTENSIONES_DOCUMENTO:
            errores.append(f"Formato no habilitado: {ruta.name}")
            continue
        try:
            texto = ruta.read_text(encoding="utf-8", errors="replace")
        except OSError:
            errores.append(f"No se pudo leer {ruta.name}.")
            continue
        lineas = texto.splitlines()
        for numero, linea in enumerate(lineas, start=1):
            palabras = set(_tokens(linea))
            coincidencias = consultas & palabras
            if not coincidencias:
                continue
            puntuacion = len(coincidencias) / (len(consultas) ** 0.5 * max(1, len(palabras)) ** 0.25)
            extracto = redactar_texto(linea.strip())[:800]
            candidatos.append((puntuacion, ruta, numero, extracto))
    candidatos.sort(key=lambda elemento: (-elemento[0], str(elemento[1]), elemento[2]))
    evidencias = [
        Evidencia(
            fuente=str(ruta.relative_to(configuracion.raiz)),
            linea_inicio=linea,
            linea_fin=linea,
            extracto=extracto,
        )
        for _, ruta, linea, extracto in candidatos[:20]
    ]
    hallazgos = [
        Hallazgo(
            codigo="COINCIDENCIA_LOCAL",
            severidad="informativa",
            titulo=f"Pasaje relacionado en {evidencia.fuente}",
            detalle=f"Coincidencia textual local en la línea {evidencia.linea_inicio}; requiere lectura crítica.",
            evidencias=[evidencia],
        )
        for evidencia in evidencias
    ]
    advertencia = " La búsqueda es local y léxica; no consulta literatura en Internet ni evalúa calidad científica."
    if errores:
        advertencia += f" Fuentes omitidas: {len(errores)}."
    return ResultadoAgente(
        agente="investigador_cientifico",
        estado=EstadoResultado.COMPLETADO if evidencias else EstadoResultado.SIN_EVIDENCIA,
        resumen=(
            f"Se encontraron {len(evidencias)} pasajes para {len(consultas)} términos."
            if evidencias
            else "No se hallaron coincidencias en las fuentes locales disponibles."
        )
        + advertencia,
        hallazgos=hallazgos,
        evidencias=evidencias,
        metricas={"terminos_consulta": len(consultas), "pasajes_encontrados": len(evidencias)},
    )


def herramienta_investigacion(
    configuracion: Configuracion,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Construye el manejador cerrado utilizado por el registro seguro."""

    def ejecutar(parametros: dict[str, Any]) -> dict[str, Any]:
        consulta = str(parametros.get("consulta", ""))
        fuentes = parametros.get("fuentes")
        if not isinstance(fuentes, list) or any(not isinstance(ruta, str) for ruta in fuentes):
            fuentes = None
        return investigar(consulta, configuracion, fuentes).model_dump(mode="json")

    return ejecutar
