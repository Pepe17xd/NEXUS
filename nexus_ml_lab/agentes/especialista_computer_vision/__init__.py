"""Auditoría de integridad y distribución de corpus de imágenes locales."""

from __future__ import annotations

import os
import warnings
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from ...configuracion import DIRECTORIOS_IGNORADOS, Configuracion
from ...modelos import EstadoResultado, Evidencia, Hallazgo, ResultadoAgente

EXTENSIONES_IMAGEN = frozenset({".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"})
MAX_PIXELES_IMAGEN = 40_000_000


def auditar_corpus_imagenes(directorio: Path, configuracion: Configuracion) -> ResultadoAgente:
    """Comprueba decodificación, dimensiones y conteos de un corpus por carpetas."""
    raiz_imagenes = configuracion.directorio_confinado(directorio)
    archivos: list[Path] = []
    for carpeta, subdirectorios, nombres in os.walk(raiz_imagenes, followlinks=False):
        subdirectorios[:] = sorted(
            nombre
            for nombre in subdirectorios
            if nombre not in DIRECTORIOS_IGNORADOS and not (Path(carpeta) / nombre).is_symlink()
        )
        for nombre in sorted(nombres):
            ruta = Path(carpeta) / nombre
            if ruta.suffix.lower() not in EXTENSIONES_IMAGEN or ruta.is_symlink():
                continue
            archivos.append(ruta)
            if len(archivos) >= configuracion.max_archivos:
                break
        if len(archivos) >= configuracion.max_archivos:
            break
    if not archivos:
        return ResultadoAgente(
            agente="especialista_computer_vision",
            estado=EstadoResultado.SIN_EVIDENCIA,
            resumen="No se encontraron imágenes con extensiones admitidas en el directorio indicado.",
        )

    clases: Counter[str] = Counter()
    dimensiones: list[tuple[int, int]] = []
    corruptas = 0
    demasiado_grandes = 0
    exceden_bytes = 0
    hallazgos: list[Hallazgo] = []
    for ruta in archivos:
        if ruta.stat().st_size > configuracion.max_bytes_archivo:
            exceden_bytes += 1
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(ruta) as imagen:
                    ancho, alto = imagen.size
                    modo = imagen.mode
                    imagen.verify()
            if ancho < 1 or alto < 1:
                raise ValueError("dimensión nula")
            if ancho * alto > MAX_PIXELES_IMAGEN:
                demasiado_grandes += 1
                continue
            dimensiones.append((ancho, alto))
            clase = ruta.parent.name if ruta.parent != raiz_imagenes else "sin_clase"
            clases[clase] += 1
            if modo not in {"RGB", "RGBA", "L"}:
                hallazgos.append(
                    Hallazgo(
                        codigo="CV_MODO_COLOR_NO_ESTANDAR",
                        severidad="informativa",
                        titulo="Imagen con modo de color no estándar",
                        detalle=f"La imagen {ruta.relative_to(configuracion.raiz)} usa modo {modo}.",
                        evidencias=[
                            Evidencia(
                                fuente=str(ruta.relative_to(configuracion.raiz)),
                                extracto=f"modo={modo}; tamaño={ancho}x{alto}",
                            )
                        ],
                    )
                )
        except (
            OSError,
            ValueError,
            UnidentifiedImageError,
            Image.DecompressionBombError,
            Image.DecompressionBombWarning,
        ):
            corruptas += 1
            hallazgos.append(
                Hallazgo(
                    codigo="CV_IMAGEN_NO_DECODIFICABLE",
                    severidad="media",
                    titulo="Imagen dañada o no decodificable",
                    detalle="Pillow no pudo verificar la imagen dentro del límite permitido.",
                    evidencias=[
                        Evidencia(
                            fuente=str(ruta.relative_to(configuracion.raiz)),
                            extracto=f"extensión={ruta.suffix.lower()}; bytes={ruta.stat().st_size}",
                        )
                    ],
                )
            )
    if exceden_bytes or demasiado_grandes:
        hallazgos.append(
            Hallazgo(
                codigo="CV_IMAGEN_SUPERA_LIMITE",
                severidad="informativa",
                titulo="Imágenes omitidas por límites de seguridad",
                detalle=(
                    f"Omitidas por bytes={exceden_bytes}; omitidas por píxeles={demasiado_grandes}. "
                    f"Límite de bytes={configuracion.max_bytes_archivo}; límite de píxeles={MAX_PIXELES_IMAGEN}."
                ),
                evidencias=[
                    Evidencia(
                        fuente=str(raiz_imagenes.relative_to(configuracion.raiz)),
                        extracto="límites aplicados",
                    )
                ],
            )
        )
    return ResultadoAgente(
        agente="especialista_computer_vision",
        estado=EstadoResultado.COMPLETADO,
        resumen=(
            f"Corpus de imágenes revisado: {len(dimensiones)} válidas, {corruptas} dañadas y "
            f"{exceden_bytes + demasiado_grandes} omitidas por límites. No se ejecutó clasificación ni detección."
        ),
        hallazgos=hallazgos[:200],
        evidencias=[hallazgo.evidencias[0] for hallazgo in hallazgos[:100]],
        metricas={
            "archivos_revisados": len(archivos),
            "imagenes_validas": len(dimensiones),
            "imagenes_danadas": corruptas,
            "imagenes_omitidas": exceden_bytes + demasiado_grandes,
            "clases": len(clases),
            "limite_bytes": configuracion.max_bytes_archivo,
            "limite_pixeles": MAX_PIXELES_IMAGEN,
        },
    )


def herramienta_auditar_imagenes(configuracion: Configuracion) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def ejecutar(parametros: dict[str, Any]) -> dict[str, Any]:
        directorio = parametros.get("directorio_imagenes")
        if not isinstance(directorio, str) or not directorio:
            raise ValueError("La auditoría de imágenes requiere un directorio declarado.")
        return auditar_corpus_imagenes(Path(directorio), configuracion).model_dump(mode="json")

    return ejecutar
