"""Catálogo explícito: los perfiles pendientes no se pueden invocar."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class FichaAgente:
    identificador: str
    nombre: str
    estado: str
    responsabilidades: tuple[str, ...]
    herramientas: tuple[str, ...]


AGENTES: tuple[FichaAgente, ...] = (
    FichaAgente(
        "orquestador",
        "Orquestador",
        "funcional",
        ("coordinar el flujo y generar informes",),
        ("flujo LangGraph",),
    ),
    FichaAgente(
        "planificador",
        "Planificador",
        "funcional",
        ("clasificar objetivos y crear tareas soportadas",),
        ("catálogo de capacidades",),
    ),
    FichaAgente(
        "ejecutor",
        "Ejecutor",
        "funcional",
        ("invocar herramientas registradas con permisos",),
        ("registro cerrado de herramientas",),
    ),
    FichaAgente(
        "verificador",
        "Verificador",
        "funcional",
        ("validar estructura, estado y evidencia de resultados",),
        ("modelos Pydantic",),
    ),
    FichaAgente(
        "investigador_cientifico",
        "Investigador científico",
        "funcional",
        ("buscar pasajes en documentos locales y citarlos",),
        ("lectura de Markdown, texto, RST y CSV",),
    ),
    FichaAgente(
        "cientifico_datos",
        "Científico de datos",
        "funcional",
        ("perfilar dimensiones, tipos, faltantes, constantes y duplicados de CSV locales",),
        ("perfilar_datos",),
    ),
    FichaAgente(
        "ingeniero_ml",
        "Ingeniero de Machine Learning",
        "funcional",
        (
            "entrenar baselines tabulares y ejecutar laboratorios CSV con selección por validación cruzada, "
            "evaluación holdout y exportación JSON segura",
        ),
        ("entrenar_baseline_tabular", "ejecutar_laboratorio_csv"),
    ),
    FichaAgente(
        "especialista_deep_learning",
        "Especialista en Deep Learning",
        "funcional",
        ("entrenar un MLP tabular de dos capas ocultas en CPU con límites de filas y columnas",),
        ("entrenar_mlp_tabular",),
    ),
    FichaAgente(
        "especialista_computer_vision",
        "Especialista en Computer Vision",
        "funcional",
        ("auditar integridad, decodificación, tamaños y distribución de corpus de imágenes",),
        ("auditar_corpus_imagenes",),
    ),
    FichaAgente(
        "especialista_nlp",
        "Especialista en NLP",
        "funcional",
        ("evaluar clasificación textual con TF-IDF y regresión logística",),
        ("clasificar_texto_tfidf",),
    ),
    FichaAgente(
        "especialista_reinforcement_learning",
        "Especialista en Reinforcement Learning",
        "funcional",
        ("entrenar Q-learning tabular en un GridWorld determinista interno",),
        ("entrenar_q_learning_gridworld",),
    ),
    FichaAgente(
        "especialista_series_temporales",
        "Especialista en Series Temporales",
        "funcional",
        ("pronosticar una serie univariada con rezagos y corte cronológico sin fuga futura",),
        ("pronosticar_serie_univariada",),
    ),
    FichaAgente(
        "especialista_aprendizaje_no_supervisado",
        "Especialista en Aprendizaje No Supervisado",
        "funcional",
        ("agrupar variables numéricas con KMeans y selección silhouette acotada",),
        ("agrupar_datos_kmeans",),
    ),
    FichaAgente(
        "especialista_optimizacion",
        "Especialista en Optimización",
        "funcional",
        ("buscar hiperparámetros de regularización para clasificación con validación cruzada",),
        ("optimizar_clasificador_logistico",),
    ),
    FichaAgente(
        "bug_hunter",
        "Bug Hunter",
        "funcional",
        ("analizar AST, dependencias y calidad de tablas",),
        ("lectura limitada de Python y manifiestos; auditoría de CSV",),
    ),
    FichaAgente(
        "adversarial_agent",
        "Adversarial Agent",
        "funcional",
        ("evaluar señales de fuga y disparidades; medir robustez de un estimador suministrado",),
        ("auditoría independiente de CSV; API controlada de evaluación sklearn",),
    ),
    FichaAgente(
        "evaluador_modelos",
        "Evaluador de modelos",
        "funcional",
        ("comparar baselines y Dummy mediante tres folds con métricas tipadas",),
        ("evaluar_baselines_cv",),
    ),
    FichaAgente(
        "revisor_codigo",
        "Revisor de código",
        "funcional",
        ("revisar AST, documentación pública, longitud y complejidad con evidencia de línea",),
        ("revisar_mantenibilidad_python",),
    ),
)


def agentes_disponibles() -> tuple[FichaAgente, ...]:
    return tuple(agente for agente in AGENTES if agente.estado == "funcional")
