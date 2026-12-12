"""Preparación y publicación segura de artefactos de un proyecto CSV."""

from __future__ import annotations

import hashlib
import json
import os
import resource
import shutil
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from ...configuracion import Configuracion
from ...modelos import InformeEjecucion, Solicitud
from ...seguridad import redactar
from .laboratorio_csv import ContextoLaboratorioCSV, _guardar_informe

_ARCHIVOS_ENTREGA = (
    "informe_csv.json",
    "informe_csv.md",
    "modelo.json",
    "modelo.joblib",
    "reproducir.py",
    "requirements.txt",
    "comparacion_modelos.png",
    "auditoria.json",
    "decisiones_agentes.json",
    "configuracion_experimento.json",
    "tiempos_ejecucion.json",
    "README_resultados.md",
    "manifiesto_sha256.json",
)


def crear_grafico_comparativo(directorio: Path, reporte: dict[str, Any]) -> str | None:
    """Grafica puntuaciones de validación cruzada observadas durante el entrenamiento."""
    experimentos = [
        item
        for item in reporte.get("experimentos", [])
        if item.get("estado") == "completado" and isinstance((item.get("metricas_cv") or {}).get("media"), (int, float))
    ]
    if not experimentos:
        return None
    os.environ.setdefault("MPLCONFIGDIR", str(directorio / "cache_mpl"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    objetivo = reporte.get("objetivo") or {}
    regresion = objetivo.get("tipo_confirmado") == "regresion"
    nombres = [str(item.get("modelo", "modelo")) for item in experimentos]
    valores = [float(item["metricas_cv"]["media"]) for item in experimentos]
    errores = [float(item["metricas_cv"]["desviacion"]) for item in experimentos]
    if regresion:
        valores = [-valor for valor in valores]
        etiqueta = "MAE de validación cruzada (menor es mejor)"
    else:
        etiqueta = "F1 macro de validación cruzada (mayor es mejor)"
    alto = max(4.0, min(10.0, 1.2 + len(nombres) * 0.5))
    figura, eje = plt.subplots(figsize=(9, alto), constrained_layout=True)
    posiciones = list(range(len(nombres)))
    eje.barh(posiciones, valores, xerr=errores, color="#276678", alpha=0.88, capsize=3)
    eje.set_yticks(posiciones, nombres)
    eje.invert_yaxis()
    eje.set_xlabel(etiqueta)
    eje.set_title("Comparación de modelos en train mediante validación cruzada")
    eje.grid(axis="x", alpha=0.25)
    ruta = directorio / "comparacion_modelos.png"
    figura.savefig(ruta, dpi=150)
    plt.close(figura)
    os.chmod(ruta, 0o600)
    return ruta.name


def _escribir_json_privado(ruta: Path, contenido: Any) -> None:
    texto = json.dumps(redactar(contenido), ensure_ascii=False, indent=2, allow_nan=False, default=str)
    descriptor = os.open(ruta, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as archivo:
        archivo.write(texto)
        archivo.write("\n")


def _publicar_archivos(origen: Path, destino: Path, raiz: Path) -> list[str]:
    """Copia solo nombres fijos del experimento a una carpeta nueva del proyecto."""
    relativo = destino.relative_to(raiz)
    actual = raiz
    for parte in relativo.parts:
        actual = actual / parte
        if actual.is_symlink():
            raise PermissionError("La publicación rechaza enlaces simbólicos en su ruta de destino.")
    if destino.exists():
        raise FileExistsError("La carpeta de resultados ya existe; no se sobrescribirá.")
    destino.mkdir(parents=True, mode=0o700, exist_ok=False)
    os.chmod(destino, 0o700)
    publicados: list[str] = []
    for nombre in _ARCHIVOS_ENTREGA:
        fuente = origen / nombre
        if not fuente.is_file() or fuente.is_symlink():
            continue
        salida = destino / nombre
        descriptor = os.open(
            salida,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
            0o600,
        )
        with fuente.open("rb") as lectura, os.fdopen(descriptor, "wb") as escritura:
            shutil.copyfileobj(lectura, escritura)
            escritura.flush()
            os.fsync(escritura.fileno())
        publicados.append(nombre)
    return publicados


def crear_manifiesto_sha256(directorio: Path) -> dict[str, Any]:
    """Calcula huellas de todos los archivos inmediatos, excepto el manifiesto autorreferente."""
    archivos: dict[str, str] = {}
    for ruta in sorted(directorio.iterdir(), key=lambda elemento: elemento.name):
        if ruta.name == "manifiesto_sha256.json":
            continue
        if ruta.is_symlink() or not ruta.is_file():
            raise PermissionError("El manifiesto solo admite archivos regulares sin enlaces simbólicos.")
        archivos[ruta.name] = hashlib.sha256(ruta.read_bytes()).hexdigest()
    if not archivos:
        raise ValueError("No se puede crear un manifiesto vacío.")
    return {"formato": "nexus-manifiesto-sha256-v1", "algoritmo": "sha256", "archivos": archivos}


def verificar_manifiesto_sha256(directorio: Path) -> dict[str, Any]:
    """Compara hashes y el conjunto exacto de archivos presentes en una entrega."""
    ruta_manifiesto = directorio / "manifiesto_sha256.json"
    if ruta_manifiesto.is_symlink() or not ruta_manifiesto.is_file():
        return {"valido": False, "errores": ["Falta el manifiesto regular de SHA-256."]}
    try:
        manifiesto = json.loads(ruta_manifiesto.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {"valido": False, "errores": ["El manifiesto no contiene JSON válido."]}
    if not isinstance(manifiesto, dict):
        return {"valido": False, "errores": ["La raíz del manifiesto debe ser un objeto JSON."]}
    esperados = manifiesto.get("archivos")
    if manifiesto.get("formato") != "nexus-manifiesto-sha256-v1" or manifiesto.get("algoritmo") != "sha256":
        return {"valido": False, "errores": ["La versión o algoritmo del manifiesto no son compatibles."]}
    if not isinstance(esperados, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in esperados.items()
    ):
        return {"valido": False, "errores": ["La lista de huellas está mal formada."]}
    rutas = list(directorio.iterdir())
    no_regulares = [
        ruta.name
        for ruta in rutas
        if ruta.name != "manifiesto_sha256.json" and (ruta.is_symlink() or not ruta.is_file())
    ]
    presentes = {
        ruta.name
        for ruta in rutas
        if ruta.name != "manifiesto_sha256.json" and ruta.is_file() and not ruta.is_symlink()
    }
    errores: list[str] = []
    if no_regulares:
        errores.append("La entrega contiene enlaces simbólicos o entradas que no son archivos regulares.")
    if presentes != set(esperados):
        errores.append("El conjunto de archivos cambió desde la creación del manifiesto.")
    for nombre, esperado in esperados.items():
        if Path(nombre).name != nombre or nombre in {".", ".."}:
            errores.append(f"Nombre de archivo no confinado en el manifiesto: {nombre!r}.")
            continue
        ruta = directorio / nombre
        if ruta.is_symlink() or not ruta.is_file():
            errores.append(f"El archivo {nombre} falta o no es regular.")
        elif hashlib.sha256(ruta.read_bytes()).hexdigest() != esperado:
            errores.append(f"La huella SHA-256 de {nombre} no coincide.")
    return {"valido": not errores, "errores": errores, "archivos_verificados": len(esperados)}


def finalizar_entrega_csv(
    configuracion: Configuracion,
    contexto: ContextoLaboratorioCSV,
    solicitud: Solicitud,
    informe: InformeEjecucion,
    estado_grafo: dict[str, Any],
    inicio_monotonic: float,
) -> Path | None:
    """Completa informes, registros, gráfico y copia los entregables permitidos."""
    sesion = contexto.sesion
    if not solicitud.modo_autonomo or sesion is None or sesion.modelo is None or not solicitud.csv:
        return None
    reporte = sesion.reporte
    requeridas = set(reporte.get("auditorias_requeridas", []))
    auditorias = reporte.get("auditorias", {})
    if (
        reporte.get("estado") != "completado"
        or not requeridas.issubset(auditorias)
        or auditorias.get("evaluador_modelos", {}).get("estado") != "aprobado"
        or auditorias.get("revisor_codigo", {}).get("estado") != "aprobado"
    ):
        return None
    identidad = {
        "motor": "nexus-csv-engine-v1",
        "dataset_sha256": reporte.get("identificador_dataset_sha256"),
        "objetivo": solicitud.objetivo.strip(),
        "columna_objetivo": (reporte.get("objetivo") or {}).get("columna_objetivo"),
        "tipo_problema": (reporte.get("objetivo") or {}).get("tipo_confirmado"),
        "semilla": solicitud.semilla,
        "presupuesto_experimentos": solicitud.presupuesto_experimentos,
    }
    id_proyecto = hashlib.sha256(
        json.dumps(identidad, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()[:24]
    reporte["id_proyecto"] = id_proyecto
    reporte["id_ejecucion"] = informe.id_ejecucion
    reporte["configuracion_experimento"]["id_proyecto"] = id_proyecto
    grafico = crear_grafico_comparativo(sesion.directorio_experimento, reporte)
    if grafico:
        reporte["grafico_comparacion"] = grafico
    externo = contexto.proveedor_llm is not None
    reporte["supervision"] = {
        "motor": "NVIDIA Nemotron con orquestación LangGraph local" if externo else "planificador_local_determinista",
        "procesamiento_externo": externo,
        "aviso": (
            "NVIDIA recibió la instrucción y metadatos de columnas; el CSV y sus valores de filas "
            "permanecieron locales."
            if externo
            else "La interpretación offline usa coincidencias explicables; no invocó NVIDIA Nemotron."
        ),
    }
    if "evaluador_modelos" in reporte.get("auditorias", {}):
        aprobado = reporte["auditorias"]["evaluador_modelos"].get("estado") == "aprobado"
        reporte["evaluacion_independiente"] = "aprobada" if aprobado else "rechazada"
    reporte["revisor_codigo"] = (reporte.get("auditorias") or {}).get("revisor_codigo", {}).get("estado", "pendiente")
    _guardar_informe(sesion.directorio_experimento, reporte)

    decisiones: list[dict[str, Any]] = []
    resultados_por_tarea = {resultado.tarea_id: resultado for resultado in informe.resultados if resultado.tarea_id}
    verificaciones_por_tarea: dict[str, list[dict[str, Any]]] = {}
    for verificacion in estado_grafo.get("verificaciones", []):
        verificaciones_por_tarea.setdefault(str(verificacion.get("tarea")), []).append(verificacion)
    for tarea in informe.tareas:
        resultado = resultados_por_tarea.get(tarea.id)
        decisiones.append(
            {
                "agente": tarea.agente,
                "tarea_id": tarea.id,
                "herramienta": tarea.herramienta,
                "dependencias": tarea.dependencias,
                "intento_final": tarea.intento,
                "estado": resultado.estado.value if resultado else "sin_resultado",
                "resumen": resultado.resumen if resultado else "",
                "metricas": resultado.metricas if resultado else {},
                "verificaciones": verificaciones_por_tarea.get(tarea.id, []),
                "razon_replanificacion": tarea.razon_replanificacion,
            }
        )
    _escribir_json_privado(sesion.directorio_experimento / "decisiones_agentes.json", decisiones)
    _escribir_json_privado(
        sesion.directorio_experimento / "auditoria.json",
        {
            "estado": reporte.get("estado"),
            "evaluacion_independiente": reporte.get("evaluacion_independiente", "pendiente"),
            "auditorias": reporte.get("auditorias", {}),
            "hallazgos": [
                hallazgo.model_dump(mode="json")
                for resultado in informe.resultados
                for hallazgo in resultado.hallazgos
            ],
        },
    )
    _escribir_json_privado(
        sesion.directorio_experimento / "configuracion_experimento.json",
        {
            "id_proyecto": id_proyecto,
            "id_experimento": informe.id_ejecucion,
            "objetivo_usuario": solicitud.objetivo,
            "decision_objetivo": reporte.get("decision_supervisor"),
            "dataset_sha256": reporte.get("identificador_dataset_sha256"),
            "configuracion": reporte.get("configuracion_experimento"),
            "preprocesamiento": reporte.get("preprocesamiento"),
            "modelo_seleccionado": reporte.get("modelo_seleccionado"),
            "dependencias_reproducibles": "requirements.txt",
        },
    )
    _escribir_json_privado(
        sesion.directorio_experimento / "tiempos_ejecucion.json",
        {
            "inicio_monotonic": round(inicio_monotonic, 6),
            "duracion_total_segundos": round(time.monotonic() - inicio_monotonic, 6),
            "duracion_grafo_segundos": informe.verificacion.get("segundos"),
            "concurrencia_maxima_observada": estado_grafo.get("concurrencia_maxima", 1),
            "concurrencia_configurada": estado_grafo.get("concurrencia_configurada", 1),
            "cpu_logicas_disponibles": os.cpu_count(),
            "memoria_dataframe_bytes": int(sesion.datos.memory_usage(index=True, deep=True).sum()),
            "rss_pico_proceso_mb": round(
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1024 if sys.platform.startswith("linux") else 1)
                / (1024**2),
                3,
            ),
            "alcance_rss": "Máximo residente del proceso desde su inicio; no es una medición aislada del experimento.",
            "tareas": {
                resultado.tarea_id: resultado.metricas.get("segundos_ejecucion")
                for resultado in informe.resultados
                if resultado.tarea_id
            },
            "modelos": [
                {
                    "nombre": elemento.get("modelo"),
                    "estado": elemento.get("estado"),
                    "segundos": elemento.get("segundos"),
                }
                for elemento in reporte.get("experimentos", [])
            ],
        },
    )
    _guardar_informe(sesion.directorio_experimento, reporte)
    ruta_csv = configuracion.ruta_confinada(solicitud.csv)
    destino = ruta_csv.parent / "resultados" / id_proyecto / "entrega_final"
    try:
        destino.relative_to(configuracion.raiz)
    except ValueError as error:
        raise PermissionError("La carpeta de resultados debe permanecer dentro del proyecto.") from error
    if destino.exists() or destino.is_symlink():
        raise FileExistsError("La entrega oficial ya existe; no se sobrescribirá.")
    staging = destino.parent / f".staging-{informe.id_ejecucion}-{uuid.uuid4().hex}"
    if destino.parent.is_symlink():
        raise PermissionError("El directorio de resultados no puede ser un enlace simbólico.")
    publicados = _publicar_archivos(sesion.directorio_experimento, staging, configuracion.raiz)
    destino_absoluto = staging.resolve(strict=True)
    publicados.extend(
        [
            "README_resultados.md",
            "informe_final.md",
            "auditoria_final.json",
            "metricas.json",
            "configuracion.json",
            "modelo_final.joblib",
            "predecir.py",
            "README.md",
            "manifiesto_sha256.json",
        ]
    )
    reporte["publicacion"] = {
        "directorio": str(destino.relative_to(configuracion.raiz)),
        "archivos": publicados,
    }
    _guardar_informe(sesion.directorio_experimento, reporte)
    leerme = (
        "# Entrega de proyecto NEXUS ML LAB\n\n"
        f"Proyecto: `{id_proyecto}`. Ejecución: `{informe.id_ejecucion}`.\n\n"
        "El informe, la configuración, las métricas, la auditoría, las decisiones de agentes, "
        "el código reproducible y el gráfico se generaron desde ejecuciones reales.\n\n"
        "`modelo.json` es un estado data-only. `modelo.joblib` contiene el pipeline ajustado y es "
        "un artefacto ejecutable de confianza producido por esta ejecución; no cargue archivos joblib externos.\n\n"
        "`manifiesto_sha256.json` registra SHA-256 de los archivos de esta carpeta, "
        "excepto del propio manifiesto.\n\n"
        "Para reproducir la selección y el holdout, instale las versiones de `requirements.txt` y ejecute "
        "`python reproducir.py`. El script verifica la huella del CSV y no realiza solicitudes de red.\n"
    )
    _escribir_texto_entrega(destino_absoluto / "README_resultados.md", leerme)
    for nombre in ("informe_csv.json", "informe_csv.md"):
        _copiar_reemplazando_privado(sesion.directorio_experimento / nombre, destino_absoluto / nombre)
    _copiar_nuevo(destino_absoluto / "informe_csv.md", destino_absoluto / "informe_final.md")
    _copiar_nuevo(destino_absoluto / "auditoria.json", destino_absoluto / "auditoria_final.json")
    _copiar_nuevo(destino_absoluto / "configuracion_experimento.json", destino_absoluto / "configuracion.json")
    _copiar_nuevo(destino_absoluto / "modelo.joblib", destino_absoluto / "modelo_final.joblib")
    _escribir_json_privado(
        destino_absoluto / "metricas.json",
        {
            "modelo_seleccionado": reporte.get("modelo_seleccionado"),
            "validacion_cruzada": [
                {
                    "modelo": elemento.get("modelo"),
                    "estado": elemento.get("estado"),
                    "metricas_cv": elemento.get("metricas_cv"),
                    "segundos": elemento.get("segundos"),
                }
                for elemento in reporte.get("experimentos", [])
            ],
            "metricas_holdout": reporte.get("metricas_holdout"),
            "benchmark_convencional": reporte.get("benchmark_convencional"),
        },
    )
    _crear_script_prediccion(destino_absoluto / "predecir.py")
    _escribir_texto_entrega(
        destino_absoluto / "README.md",
        "# Entrega oficial NEXUS ML LAB\n\n"
        f"Proyecto `{id_proyecto}`, ejecución `{informe.id_ejecucion}`. "
        "Las auditorías independientes aprobaron esta entrega.\n\n"
        "`modelo_final.joblib` solo debe cargarse si el manifiesto SHA-256 de esta entrega coincide. "
        "Joblib puede ejecutar código al deserializar; no sustituya el archivo por un modelo de terceros.\n\n"
        "Para inferencia, coloque el CSV dentro del proyecto y ejecute:\n\n"
        "```sh\npython predecir.py --csv nuevo.csv --salida predicciones.csv\n```\n\n"
        "El pipeline acepta faltantes y categorías no observadas, valida tipos y columnas requeridas, "
        "ignora columnas adicionales y no sobrescribe resultados existentes.\n\n"
        "Para reproducir el entrenamiento, ejecute `python reproducir.py --csv ruta/al/dataset.csv`.\n",
    )
    _escribir_json_privado(destino_absoluto / "manifiesto_sha256.json", crear_manifiesto_sha256(destino_absoluto))
    # El cambio de nombre del directorio es la única operación que hace visible la entrega completa.
    bloqueo = destino.parent / ".publicacion.lock"
    descriptor = os.open(bloqueo, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    os.close(descriptor)
    try:
        if destino.exists() or destino.is_symlink():
            raise FileExistsError("La entrega oficial ya existe; no se sobrescribirá.")
        os.rename(destino_absoluto, destino)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    finally:
        bloqueo.unlink(missing_ok=True)
    return destino.resolve(strict=True)


def _copiar_reemplazando_privado(fuente: Path, destino: Path) -> None:
    """Reemplaza solo el informe Markdown de la carpeta recién creada."""
    if destino.is_symlink():
        raise PermissionError("El informe publicado no puede ser un enlace simbólico.")
    descriptor = os.open(
        destino,
        os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0),
        0o600,
    )
    with fuente.open("rb") as lectura, os.fdopen(descriptor, "wb") as escritura:
        shutil.copyfileobj(lectura, escritura)
        escritura.flush()
        os.fsync(escritura.fileno())


def _escribir_texto_entrega(ruta: Path, contenido: str) -> None:
    """Crea una guía de entrega con permisos restringidos y sin seguir enlaces."""
    descriptor = os.open(ruta, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as archivo:
        archivo.write(contenido)


def _copiar_nuevo(fuente: Path, destino: Path) -> None:
    """Copia un artefacto con nombre de contrato sin reemplazar archivos existentes."""
    descriptor = os.open(destino, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with fuente.open("rb") as lectura, os.fdopen(descriptor, "wb") as escritura:
        shutil.copyfileobj(lectura, escritura)
        escritura.flush()
        os.fsync(escritura.fileno())


def _crear_script_prediccion(ruta: Path) -> None:
    """Crea un lanzador sin lógica ejecutable derivada de texto del LLM o del dataset."""
    _escribir_texto_entrega(
        ruta,
        '''"""Lanzador de inferencia para una entrega NEXUS ML LAB verificada."""

from __future__ import annotations

import sys
from pathlib import Path

directorio = Path(__file__).resolve().parent
raices = [padre for padre in directorio.parents if (padre / ".nexus_ml_lab").is_dir()]
if not raices:
    raise SystemExit("No se encontró la raíz NEXUS con su directorio de experimentos local.")
raiz = raices[0]
sys.path.insert(0, str(raiz))
from nexus_ml_lab.cli import main

raise SystemExit(main([
    "predecir-csv",
    "--raiz", str(raiz),
    "--artefactos", str(directorio),
    *sys.argv[1:],
]))
''',
    )
