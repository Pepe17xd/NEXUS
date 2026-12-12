"""Inferencia confinada desde una entrega CSV generada por NEXUS."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ...configuracion import Configuracion
from ...datos import leer_csv_seguro
from .entrega_csv import verificar_manifiesto_sha256


def _verificar_entrega(configuracion: Configuracion, directorio: str | Path) -> tuple[Path, dict[str, Any]]:
    """Valida ubicación, manifiesto y huella declarada antes de tocar el modelo ejecutable."""
    ruta = configuracion.directorio_confinado(directorio)
    try:
        relativo = ruta.relative_to(configuracion.raiz)
    except ValueError as error:
        raise PermissionError("La entrega debe permanecer dentro del proyecto configurado.") from error
    if (
        len(relativo.parts) < 3
        or relativo.parts[-3] != "resultados"
        or relativo.parts[-1] != "entrega_final"
        or len(relativo.parts[-2]) != 24
        or any(caracter not in "0123456789abcdef" for caracter in relativo.parts[-2])
    ):
        raise PermissionError("Solo se admiten entregas finales NEXUS confinadas bajo resultados/.")
    if any((ruta / nombre).is_symlink() for nombre in ("manifiesto_sha256.json", "informe_csv.json")):
        raise PermissionError("La entrega contiene metadatos enlazados fuera del proyecto.")
    verificacion = verificar_manifiesto_sha256(ruta)
    if not verificacion.get("valido"):
        raise ValueError("La integridad de la entrega falló; no se cargará el modelo.")
    informe = json.loads((ruta / "informe_csv.json").read_text(encoding="utf-8"))
    if not isinstance(informe, dict) or informe.get("formato") != "nexus-informe-csv-v1":
        raise ValueError("La entrega no contiene un informe de entrenamiento NEXUS compatible.")
    if informe.get("estado") != "completado":
        raise ValueError("La entrega no superó todas las auditorías requeridas.")
    configuracion_entrega = json.loads((ruta / "configuracion.json").read_text(encoding="utf-8"))
    if (
        informe.get("id_proyecto") != relativo.parts[-2]
        or not isinstance(configuracion_entrega, dict)
        or configuracion_entrega.get("id_proyecto") != relativo.parts[-2]
    ):
        raise ValueError("El identificador del proyecto no coincide con la configuración de la entrega.")
    auditorias = informe.get("auditorias") or {}
    if auditorias.get("evaluador_modelos", {}).get("estado") != "aprobado":
        raise ValueError("La evaluación independiente no aprobó este modelo.")
    if auditorias.get("revisor_codigo", {}).get("estado") != "aprobado":
        raise ValueError("El código reproducible no superó la revisión estática.")
    artefacto = (informe.get("exportacion") or {}).get("modelo_entrenado") or {}
    nombre = artefacto.get("archivo")
    esperado = artefacto.get("sha256")
    if nombre != "modelo.joblib" or not isinstance(esperado, str):
        raise ValueError("El informe no autoriza un modelo ejecutable NEXUS conocido.")
    modelo_interno = ruta / nombre
    modelo = ruta / "modelo_final.joblib"
    if any(archivo.is_symlink() or not archivo.is_file() for archivo in (modelo_interno, modelo)):
        raise PermissionError("El modelo ejecutable falta o no es un archivo regular.")
    real_interno = hashlib.sha256(modelo_interno.read_bytes()).hexdigest()
    real = hashlib.sha256(modelo.read_bytes()).hexdigest()
    if real != esperado or real_interno != esperado:
        raise ValueError("El hash del modelo no coincide con el informe; no se cargará.")
    return ruta, informe


def _preparar_entrada(datos: pd.DataFrame, informe: dict[str, Any]) -> tuple[pd.DataFrame, list[str]]:
    preparacion = informe.get("preprocesamiento") or {}
    numericas = list(preparacion.get("predictores_numericos", []))
    categoricas = list(preparacion.get("predictores_categoricos", []))
    requeridas = numericas + categoricas
    orden = list(preparacion.get("orden_predictores", requeridas))
    if set(orden) != set(requeridas) or len(orden) != len(requeridas):
        raise ValueError("El informe de entrenamiento tiene una lista de columnas inconsistente.")
    faltantes = sorted(set(requeridas).difference(datos.columns))
    if faltantes:
        raise ValueError(f"Al CSV de predicción le faltan columnas requeridas: {faltantes}.")
    ignoradas = sorted(set(map(str, datos.columns)).difference(requeridas))
    entrada = datos[orden].copy()
    for columna in numericas:
        original = entrada[columna]
        convertida = pd.to_numeric(original, errors="coerce")
        incompatibles = original.notna() & convertida.isna()
        if bool(incompatibles.any()):
            raise ValueError(f"La columna numérica {columna!r} contiene valores con tipo incompatible.")
        entrada[columna] = convertida.replace([np.inf, -np.inf], np.nan)
    for columna in categoricas:
        normalizada = entrada[columna].astype("string")
        entrada[columna] = normalizada.astype(object).where(normalizada.notna(), np.nan)
    return entrada, ignoradas


def predecir_csv(
    configuracion: Configuracion,
    *,
    directorio_entrega: str | Path,
    csv: str | Path,
    salida: str | Path,
) -> dict[str, Any]:
    """Predice sobre filas nuevas y publica un CSV nuevo sin sobrescribir archivos."""
    entrega, informe = _verificar_entrega(configuracion, directorio_entrega)
    datos = leer_csv_seguro(configuracion, str(csv))
    if not len(datos):
        raise ValueError("El CSV de predicción no contiene filas.")
    entrada, ignoradas = _preparar_entrada(datos, informe)
    try:
        modelo = joblib.load(entrega / "modelo_final.joblib")
    except Exception as error:
        raise ValueError(f"No se pudo cargar el modelo NEXUS validado ({type(error).__name__}).") from None
    if not hasattr(modelo, "predict") or not hasattr(modelo, "named_steps"):
        raise ValueError("El artefacto validado no implementa el pipeline de predicción esperado.")
    caracteristicas = list(getattr(modelo, "feature_names_in_", []))
    if caracteristicas and caracteristicas != list(entrada.columns):
        raise ValueError("Las columnas ordenadas del pipeline no coinciden con las columnas de entrada.")
    predicciones = np.asarray(modelo.predict(entrada))
    resultado = pd.DataFrame({"fila": np.arange(len(entrada)), "prediccion": predicciones})
    estimador = modelo.named_steps.get("estimador")
    probabilidades: list[str] = []
    mapa_clases: dict[str, Any] = {}
    if estimador is not None and hasattr(estimador, "predict_proba"):
        matriz = np.asarray(modelo.predict_proba(entrada), dtype=float)
        for indice in range(matriz.shape[1]):
            columna = f"probabilidad_clase_{indice}"
            resultado[columna] = matriz[:, indice]
            probabilidades.append(columna)
            mapa_clases[columna] = np.asarray(estimador.classes_).tolist()[indice]
    destino = configuracion.ruta_confinada(salida, debe_existir=False)
    if destino.exists() or destino.is_symlink():
        raise FileExistsError("El archivo de predicciones ya existe; no se sobrescribirá.")
    if not destino.parent.is_dir():
        raise ValueError("El directorio de salida debe existir dentro del proyecto.")
    temporal = destino.parent / f".{destino.name}.{uuid.uuid4().hex}.tmp"
    descriptor = os.open(temporal, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as archivo:
            resultado.to_csv(archivo, index=False)
            archivo.flush()
            os.fsync(archivo.fileno())
        try:
            os.link(temporal, destino, follow_symlinks=False)
        except FileExistsError:
            raise FileExistsError("El archivo de predicciones ya existe; no se sobrescribirá.") from None
        os.chmod(destino, 0o600)
    finally:
        temporal.unlink(missing_ok=True)
    return {
        "archivo": str(destino.relative_to(configuracion.raiz)),
        "filas_predichas": int(len(resultado)),
        "columnas_requeridas": list(entrada.columns),
        "columnas_adicionales_ignoradas": ignoradas,
        "columnas_probabilidad": probabilidades,
        "clases_por_columna_probabilidad": mapa_clases,
        "modelo_sha256": hashlib.sha256((entrega / "modelo_final.joblib").read_bytes()).hexdigest(),
    }
