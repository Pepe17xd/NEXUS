"""Planificador determinista de capacidades registradas y sus parámetros explícitos."""

from __future__ import annotations

from ...catalogo import agentes_disponibles
from ...configuracion import Configuracion
from ...modelos import Solicitud, Tarea


class Planificador:
    """Traduce frases de intención a tareas tipadas; no accede a archivos ni al modelo."""

    def __init__(self, configuracion: Configuracion) -> None:
        self._configuracion = configuracion
        self._activos = {agente.identificador for agente in agentes_disponibles()}

    def planificar(self, solicitud: Solicitud) -> tuple[list[Tarea], list[str]]:
        texto = solicitud.objetivo.lower()
        tareas: list[Tarea] = []
        mensajes: list[str] = []

        if solicitud.modo_autonomo:
            if not solicitud.csv:
                return [], ["El flujo autónomo requiere un CSV confinado al proyecto."]
            tareas.extend(
                [
                    Tarea(
                        id="tarea-interpretacion-objetivo-csv",
                        agente="cientifico_datos",
                        herramienta="interpretar_objetivo_csv",
                        objetivo=(
                            "Identifica el objetivo y el tipo de problema a partir de la instrucción "
                            "y el perfil CSV."
                        ),
                        parametros={
                            "csv": solicitud.csv,
                            "objetivo": solicitud.objetivo,
                            "columna_objetivo": solicitud.columna_objetivo,
                            "confirmar_problema": solicitud.confirmar_problema,
                        },
                    ),
                    Tarea(
                        id="tarea-laboratorio-csv",
                        agente="ingeniero_ml",
                        herramienta="ejecutar_laboratorio_csv",
                        objetivo="Selecciona, entrena y compara candidatos usando validación cruzada reproducible.",
                        parametros={
                            "csv": solicitud.csv,
                            "columna_objetivo": solicitud.columna_objetivo,
                            "confirmar_problema": solicitud.confirmar_problema,
                            "columna_grupo": solicitud.columna_grupo,
                            "columna_tiempo": solicitud.columna_tiempo,
                            "presupuesto_experimentos": solicitud.presupuesto_experimentos,
                            "semilla": solicitud.semilla,
                        },
                        dependencias=["tarea-interpretacion-objetivo-csv"],
                    ),
                    Tarea(
                        id="tarea-bug-hunter-laboratorio-csv",
                        agente="bug_hunter",
                        herramienta="auditar_csv_laboratorio",
                        objetivo="Audita de forma independiente integridad de datos y señales de fuga.",
                        parametros={"csv": solicitud.csv, "columna_objetivo": solicitud.columna_objetivo},
                        dependencias=["tarea-laboratorio-csv"],
                    ),
                    Tarea(
                        id="tarea-adversarial-laboratorio-csv",
                        agente="adversarial_agent",
                        herramienta="auditar_modelo_csv",
                        objetivo="Evalúa generalización, sensibilidad controlada y disparidad descriptiva.",
                        parametros={
                            "csv": solicitud.csv,
                            "columna_objetivo": solicitud.columna_objetivo,
                            "columna_grupo": solicitud.columna_grupo,
                        },
                        dependencias=["tarea-laboratorio-csv"],
                    ),
                    Tarea(
                        id="tarea-evaluador-independiente-csv",
                        agente="evaluador_modelos",
                        herramienta="auditar_modelo_entrenado_csv",
                        objetivo="Recalcula métricas del modelo sobre holdout y comprueba el registro del experimento.",
                        parametros={},
                        dependencias=["tarea-laboratorio-csv"],
                    ),
                    Tarea(
                        id="tarea-revision-codigo-generado",
                        agente="revisor_codigo",
                        herramienta="revisar_codigo_reproducible_csv",
                        objetivo="Inspecciona estáticamente el código reproducible generado para el experimento.",
                        parametros={},
                        dependencias=["tarea-laboratorio-csv"],
                    ),
                ]
            )
            return tareas[: self._configuracion.max_tareas], [
                "Flujo autónomo: interpretación y perfilado preceden al entrenamiento; las auditorías dependen "
                "del artefacto entrenado y podrán ejecutarse en paralelo."
            ]

        def contiene(*frases: str) -> bool:
            return any(frase in texto for frase in frases)

        def agregar(
            agente: str,
            herramienta: str,
            identificador: str,
            parametros: dict[str, str | int | float | bool | None | list[str]] | None = None,
        ) -> None:
            if agente not in self._activos:
                mensajes.append(f"{agente} no está habilitado en el catálogo funcional.")
                return
            tareas.append(
                Tarea(
                    id=identificador,
                    agente=agente,
                    herramienta=herramienta,
                    objetivo=solicitud.objetivo,
                    parametros=parametros or {},
                )
            )

        if contiene("laboratorio csv", "laboratorio de csv", "csv research lab"):
            if solicitud.csv:
                agregar(
                    "ingeniero_ml",
                    "ejecutar_laboratorio_csv",
                    "tarea-laboratorio-csv",
                    {
                        "csv": solicitud.csv,
                        "columna_objetivo": solicitud.columna_objetivo,
                        "confirmar_problema": solicitud.confirmar_problema,
                        "columna_grupo": solicitud.columna_grupo,
                        "columna_tiempo": solicitud.columna_tiempo,
                        "presupuesto_experimentos": solicitud.presupuesto_experimentos,
                        "semilla": solicitud.semilla,
                    },
                )
                tareas.append(
                    Tarea(
                        id="tarea-bug-hunter-laboratorio-csv",
                        agente="bug_hunter",
                        herramienta="auditar_csv_laboratorio",
                        objetivo="Audita independientemente calidad y posibles fugas del CSV del laboratorio.",
                        parametros={
                            "csv": solicitud.csv,
                            "columna_objetivo": solicitud.columna_objetivo,
                        },
                        dependencias=["tarea-laboratorio-csv"],
                    )
                )
                tareas.append(
                    Tarea(
                        id="tarea-adversarial-laboratorio-csv",
                        agente="adversarial_agent",
                        herramienta="auditar_modelo_csv",
                        objetivo="Audita independientemente generalización, disparidad y robustez controlada.",
                        parametros={
                            "csv": solicitud.csv,
                            "columna_objetivo": solicitud.columna_objetivo,
                            "columna_grupo": solicitud.columna_grupo,
                        },
                        dependencias=["tarea-laboratorio-csv"],
                    )
                )
            else:
                mensajes.append("El laboratorio CSV requiere --csv.")
            return tareas, mensajes

        if contiene("investiga", "investigación", "investigacion", "literatura", "evidencia científica", "research"):
            agregar(
                "investigador_cientifico",
                "investigar_documentos",
                "tarea-investigacion",
                {"consulta": solicitud.objetivo, "fuentes": solicitud.fuentes},
            )

        if contiene(
            "audita código", "audita codigo", "audita el código", "audita el codigo", "bug", "dependencias", "errores"
        ):
            agregar("bug_hunter", "auditar_codigo", "tarea-bug-hunter-codigo")
        if contiene("audita código", "audita codigo", "audita el código", "audita el codigo") and solicitud.csv:
            tareas.append(
                Tarea(
                    id="tarea-bug-hunter-datos",
                    agente="bug_hunter",
                    herramienta="auditar_datos_bug_hunter",
                    objetivo=solicitud.objetivo,
                    parametros={"csv": solicitud.csv, "columna_objetivo": solicitud.columna_objetivo},
                )
            )
        if contiene(
            "audita datos", "auditoría de datos", "auditoria de datos", "calidad de datos", "procesamiento de datos"
        ):
            if solicitud.csv:
                agregar(
                    "cientifico_datos",
                    "perfilar_datos",
                    "tarea-perfil-datos",
                    {"csv": solicitud.csv},
                )
                tareas.append(
                    Tarea(
                        id="tarea-bug-hunter-datos",
                        agente="bug_hunter",
                        herramienta="auditar_datos_bug_hunter",
                        objetivo=solicitud.objetivo,
                        parametros={"csv": solicitud.csv, "columna_objetivo": solicitud.columna_objetivo},
                    )
                )
            else:
                mensajes.append("El perfilado y la auditoría de datos requieren --csv.")
        if contiene(
            "perfil de datos", "perfilar datos", "perfilado", "eda", "análisis exploratorio", "analisis exploratorio"
        ):
            if solicitud.csv:
                agregar("cientifico_datos", "perfilar_datos", "tarea-perfil-datos", {"csv": solicitud.csv})
            else:
                mensajes.append("El perfilado de datos requiere --csv.")

        if contiene(
            "adversarial",
            "robustez",
            "sesgo",
            "disparidad",
            "fuga de datos",
            "data leakage",
            "leakage",
            "generalización",
            "generalizacion",
        ):
            agregar(
                "adversarial_agent",
                "auditar_datos_adversariales",
                "tarea-adversarial",
                {
                    "csv": solicitud.csv,
                    "columna_objetivo": solicitud.columna_objetivo,
                    "columna_grupo": solicitud.columna_grupo,
                },
            )

        if contiene("red neuronal", "deep learning", "mlp") and not contiene("convolucional", "imagen"):
            if solicitud.csv and solicitud.columna_objetivo:
                agregar(
                    "especialista_deep_learning",
                    "entrenar_mlp_tabular",
                    "tarea-mlp",
                    {"csv": solicitud.csv, "columna_objetivo": solicitud.columna_objetivo},
                )
            else:
                mensajes.append("El MLP tabular requiere --csv y --columna-objetivo.")
        elif contiene("entrena un modelo", "entrenar modelo", "baseline ml", "machine learning", "ingeniero ml"):
            if solicitud.csv and solicitud.columna_objetivo:
                agregar(
                    "ingeniero_ml",
                    "entrenar_baseline_tabular",
                    "tarea-baseline-ml",
                    {"csv": solicitud.csv, "columna_objetivo": solicitud.columna_objetivo},
                )
            else:
                mensajes.append("El baseline ML requiere --csv y --columna-objetivo.")

        if contiene(
            "computer vision",
            "visión por computadora",
            "vision por computadora",
            "corpus de imágenes",
            "corpus de imagenes",
        ):
            if solicitud.directorio_imagenes:
                agregar(
                    "especialista_computer_vision",
                    "auditar_corpus_imagenes",
                    "tarea-corpus-imagenes",
                    {"directorio_imagenes": solicitud.directorio_imagenes},
                )
            else:
                mensajes.append("La auditoría de Computer Vision requiere --directorio-imagenes.")

        if contiene("nlp", "lenguaje natural", "clasificación de texto", "clasificacion de texto", "texto tf-idf"):
            if solicitud.csv and solicitud.columna_texto and solicitud.columna_objetivo:
                agregar(
                    "especialista_nlp",
                    "clasificar_texto_tfidf",
                    "tarea-nlp",
                    {
                        "csv": solicitud.csv,
                        "columna_texto": solicitud.columna_texto,
                        "columna_objetivo": solicitud.columna_objetivo,
                    },
                )
            else:
                mensajes.append("La tarea NLP requiere --csv, --columna-texto y --columna-objetivo.")

        if contiene("aprendizaje por refuerzo", "reinforcement learning", "q-learning", "gridworld"):
            agregar("especialista_reinforcement_learning", "entrenar_q_learning_gridworld", "tarea-q-learning")

        if contiene("serie temporal", "series temporales", "pronóstico", "pronostico", "forecast temporal"):
            if solicitud.csv and solicitud.columna_tiempo and solicitud.columna_objetivo:
                agregar(
                    "especialista_series_temporales",
                    "pronosticar_serie_univariada",
                    "tarea-pronostico-temporal",
                    {
                        "csv": solicitud.csv,
                        "columna_tiempo": solicitud.columna_tiempo,
                        "columna_objetivo": solicitud.columna_objetivo,
                    },
                )
            else:
                mensajes.append("Las series temporales requieren --csv, --columna-tiempo y --columna-objetivo.")

        if contiene("clustering", "clusters", "kmeans", "k-means", "aprendizaje no supervisado"):
            if solicitud.csv:
                agregar(
                    "especialista_aprendizaje_no_supervisado",
                    "agrupar_datos_kmeans",
                    "tarea-clustering",
                    {"csv": solicitud.csv},
                )
            else:
                mensajes.append("El clustering requiere --csv.")

        if contiene(
            "optimiza hiperparámetros",
            "optimiza hiperparametros",
            "grid search",
            "ajuste de hiperparámetros",
            "ajuste de hiperparametros",
        ):
            if solicitud.csv and solicitud.columna_objetivo:
                agregar(
                    "especialista_optimizacion",
                    "optimizar_clasificador_logistico",
                    "tarea-optimizacion",
                    {"csv": solicitud.csv, "columna_objetivo": solicitud.columna_objetivo},
                )
            else:
                mensajes.append("La optimización requiere --csv y --columna-objetivo.")

        if contiene(
            "evalúa modelo", "evalua modelo", "evaluar modelos", "evaluación de modelo", "evaluacion de modelo"
        ):
            if solicitud.csv and solicitud.columna_objetivo:
                agregar(
                    "evaluador_modelos",
                    "evaluar_baselines_cv",
                    "tarea-evaluacion-modelos",
                    {"csv": solicitud.csv, "columna_objetivo": solicitud.columna_objetivo},
                )
            else:
                mensajes.append("La evaluación de modelos requiere --csv y --columna-objetivo.")

        if contiene(
            "revisión de mantenibilidad", "revision de mantenibilidad", "revisor de código", "revisor de codigo"
        ):
            agregar("revisor_codigo", "revisar_mantenibilidad_python", "tarea-revision-codigo")

        tareas_unicas: list[Tarea] = []
        identificadores: set[str] = set()
        for tarea in tareas:
            if tarea.id in identificadores:
                mensajes.append(f"Se omitió la ruta repetida de la tarea {tarea.id}.")
                continue
            identificadores.add(tarea.id)
            tareas_unicas.append(tarea)
        limite_alcanzado = len(tareas_unicas) > self._configuracion.max_tareas
        tareas = tareas_unicas[: self._configuracion.max_tareas]
        if not tareas:
            mensajes.append(
                "No hay una herramienta habilitada para este objetivo o faltan sus entradas obligatorias. "
                "Use nexus agentes para consultar los alcances y requisitos de cada agente."
            )
        if limite_alcanzado:
            mensajes.append(f"El plan se limitó a {self._configuracion.max_tareas} tareas.")
        return tareas, mensajes
