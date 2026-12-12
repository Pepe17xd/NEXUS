"""Ejecutor de lista cerrada de herramientas sin evaluación de comandos."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ...configuracion import Configuracion
from ...modelos import EstadoResultado, ResultadoAgente, Solicitud, Tarea
from ...seguridad import Herramienta, Permiso, RegistroHerramientas, RegistroOperaciones, redactar
from ..adversarial_agent import herramienta_adversarial
from ..bug_hunter import herramienta_auditoria_datos, herramienta_bug_hunter
from ..cientifico_datos import herramienta_perfil_datos
from ..cientifico_datos.interpretacion_csv import (
    ParametrosInterpretacionCSV,
    herramienta_interpretar_objetivo_csv,
)
from ..especialista_aprendizaje_no_supervisado import herramienta_clustering
from ..especialista_computer_vision import herramienta_auditar_imagenes
from ..especialista_deep_learning import herramienta_mlp
from ..especialista_nlp import herramienta_clasificar_texto
from ..especialista_optimizacion import herramienta_optimizacion
from ..especialista_reinforcement_learning import herramienta_q_learning
from ..especialista_series_temporales import herramienta_pronosticar
from ..evaluador_modelos import herramienta_auditoria_independiente_csv, herramienta_evaluar
from ..ingeniero_ml import herramienta_entrenar_baseline
from ..ingeniero_ml.laboratorio_csv import (
    ContextoLaboratorioCSV,
    herramienta_auditoria_adversarial_csv,
    herramienta_auditoria_csv_laboratorio,
    herramienta_laboratorio_csv,
)
from ..investigador_cientifico import herramienta_investigacion
from ..revisor_codigo import herramienta_revisar_codigo, herramienta_revisar_codigo_csv


class ParametrosInvestigacion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    consulta: str = Field(min_length=3, max_length=4000)
    fuentes: list[str] = Field(default_factory=list, max_length=30)


class ParametrosAuditoriaCodigo(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ParametrosAuditoriaCSV(BaseModel):
    model_config = ConfigDict(extra="forbid")

    csv: str = Field(min_length=1, max_length=500)
    columna_objetivo: str | None = Field(default=None, max_length=200)


class ParametrosAdversariales(BaseModel):
    model_config = ConfigDict(extra="forbid")

    csv: str | None = Field(default=None, max_length=500)
    columna_objetivo: str | None = Field(default=None, max_length=200)
    columna_grupo: str | None = Field(default=None, max_length=200)


class ParametrosCSV(BaseModel):
    model_config = ConfigDict(extra="forbid")

    csv: str = Field(min_length=1, max_length=500)


class ParametrosCSVObjetivo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    csv: str = Field(min_length=1, max_length=500)
    columna_objetivo: str = Field(min_length=1, max_length=200)


class ParametrosLaboratorioCSV(BaseModel):
    model_config = ConfigDict(extra="forbid")

    csv: str = Field(min_length=1, max_length=500)
    columna_objetivo: str | None = Field(default=None, max_length=200)
    confirmar_problema: str | None = Field(
        default=None,
        pattern="^(clasificacion_binaria|clasificacion_multiclase|regresion)$",
    )
    columna_grupo: str | None = Field(default=None, max_length=200)
    columna_tiempo: str | None = Field(default=None, max_length=200)
    presupuesto_experimentos: int = Field(default=5, ge=1, le=24)
    semilla: int = Field(default=42, ge=0, le=2**31 - 1)


class ParametrosNLP(BaseModel):
    model_config = ConfigDict(extra="forbid")

    csv: str = Field(min_length=1, max_length=500)
    columna_texto: str = Field(min_length=1, max_length=200)
    columna_objetivo: str = Field(min_length=1, max_length=200)


class ParametrosSeries(BaseModel):
    model_config = ConfigDict(extra="forbid")

    csv: str = Field(min_length=1, max_length=500)
    columna_tiempo: str = Field(min_length=1, max_length=200)
    columna_objetivo: str = Field(min_length=1, max_length=200)


class ParametrosImagenes(BaseModel):
    model_config = ConfigDict(extra="forbid")

    directorio_imagenes: str = Field(min_length=1, max_length=500)


class ParametrosQlearning(BaseModel):
    model_config = ConfigDict(extra="forbid")

    episodios: int = Field(default=300, ge=10, le=1000)
    tamanio_grilla: int = Field(default=5, ge=2, le=10)
    pasos_maximos: int = Field(default=100, ge=1, le=500)
    semilla: int = Field(default=42, ge=0, le=2**31 - 1)


class ParametrosVacios(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Ejecutor:
    """Solo puede llamar funciones instaladas durante la construcción del laboratorio."""

    def __init__(
        self,
        configuracion: Configuracion,
        registro: RegistroOperaciones,
        directorio_experimento: Path | None = None,
        contexto_laboratorio_csv: ContextoLaboratorioCSV | None = None,
    ) -> None:
        self._registro = registro
        self._contexto_laboratorio_csv = contexto_laboratorio_csv or ContextoLaboratorioCSV()
        self._herramientas = RegistroHerramientas()
        self._herramientas.registrar(
            "investigador_cientifico",
            Herramienta(
                "investigar_documentos",
                Permiso.LEER_DOCUMENTOS,
                herramienta_investigacion(configuracion),
                "Busca evidencia local en los documentos indicados.",
                ParametrosInvestigacion,
            ),
        )
        self._herramientas.registrar(
            "cientifico_datos",
            Herramienta(
                "perfilar_datos",
                Permiso.ANALIZAR_DATOS,
                herramienta_perfil_datos(configuracion),
                "Genera un perfil estructural de columnas, faltantes, constantes y duplicados.",
                ParametrosCSV,
            ),
        )
        self._herramientas.registrar(
            "cientifico_datos",
            Herramienta(
                "interpretar_objetivo_csv",
                Permiso.ANALIZAR_DATOS,
                herramienta_interpretar_objetivo_csv(configuracion, self._contexto_laboratorio_csv),
                "Propone el objetivo por evidencia lingüística y perfil CSV; no entrena modelos.",
                ParametrosInterpretacionCSV,
                timeout_segundos=configuracion.max_segundos,
            ),
        )
        self._herramientas.registrar(
            "ingeniero_ml",
            Herramienta(
                "entrenar_baseline_tabular",
                Permiso.ENTRENAR_MODELO,
                herramienta_entrenar_baseline(configuracion),
                "Entrena un baseline tabular clasificador/regresor con pipeline reproducible.",
                ParametrosCSVObjetivo,
            ),
        )
        self._herramientas.registrar(
            "ingeniero_ml",
            Herramienta(
                "ejecutar_laboratorio_csv",
                Permiso.ENTRENAR_MODELO,
                herramienta_laboratorio_csv(
                    configuracion,
                    directorio_experimento,
                    self._contexto_laboratorio_csv,
                ),
                "Perfila, prepara, compara y exporta un experimento CSV reproducible.",
                ParametrosLaboratorioCSV,
                timeout_segundos=configuracion.max_segundos,
            ),
        )
        self._herramientas.registrar(
            "bug_hunter",
            Herramienta(
                "auditar_csv_laboratorio",
                Permiso.AUDITAR_DATOS,
                herramienta_auditoria_csv_laboratorio(self._contexto_laboratorio_csv),
                "Audita calidad, duplicados, valores infinitos, constantes y fuga en el CSV del experimento.",
                ParametrosAuditoriaCSV,
                timeout_segundos=configuracion.max_segundos,
            ),
        )
        self._herramientas.registrar(
            "adversarial_agent",
            Herramienta(
                "auditar_modelo_csv",
                Permiso.AUDITAR_DATOS,
                herramienta_auditoria_adversarial_csv(self._contexto_laboratorio_csv),
                "Evalúa fuga, disparidad, brecha train/test y perturbación controlada sin modificar el modelo.",
                ParametrosAdversariales,
                timeout_segundos=configuracion.max_segundos,
            ),
        )
        self._herramientas.registrar(
            "especialista_deep_learning",
            Herramienta(
                "entrenar_mlp_tabular",
                Permiso.ENTRENAR_MODELO,
                herramienta_mlp(configuracion),
                "Entrena un MLP CPU de dos capas ocultas en datos tabulares numéricos.",
                ParametrosCSVObjetivo,
            ),
        )
        self._herramientas.registrar(
            "especialista_computer_vision",
            Herramienta(
                "auditar_corpus_imagenes",
                Permiso.AUDITAR_IMAGENES,
                herramienta_auditar_imagenes(configuracion),
                "Verifica imágenes locales, decodificación, tamaños y distribución de clases.",
                ParametrosImagenes,
            ),
        )
        self._herramientas.registrar(
            "especialista_nlp",
            Herramienta(
                "clasificar_texto_tfidf",
                Permiso.ANALIZAR_TEXTO,
                herramienta_clasificar_texto(configuracion),
                "Evalúa clasificación de texto en español con TF-IDF y regresión logística.",
                ParametrosNLP,
            ),
        )
        self._herramientas.registrar(
            "especialista_reinforcement_learning",
            Herramienta(
                "entrenar_q_learning_gridworld",
                Permiso.SIMULAR_RL,
                herramienta_q_learning(configuracion),
                "Entrena Q-learning en un GridWorld interno con límites de episodios y estados.",
                ParametrosQlearning,
            ),
        )
        self._herramientas.registrar(
            "especialista_series_temporales",
            Herramienta(
                "pronosticar_serie_univariada",
                Permiso.ANALIZAR_DATOS,
                herramienta_pronosticar(configuracion),
                "Compara regresión autorregresiva y baseline en un corte temporal sin mezclar el futuro.",
                ParametrosSeries,
            ),
        )
        self._herramientas.registrar(
            "especialista_aprendizaje_no_supervisado",
            Herramienta(
                "agrupar_datos_kmeans",
                Permiso.ANALIZAR_DATOS,
                herramienta_clustering(configuracion),
                "Selecciona KMeans entre dos y cinco clusters mediante silhouette reproducible.",
                ParametrosCSV,
            ),
        )
        self._herramientas.registrar(
            "especialista_optimizacion",
            Herramienta(
                "optimizar_clasificador_logistico",
                Permiso.OPTIMIZAR,
                herramienta_optimizacion(configuracion),
                "Busca regularización C con tres folds sobre un conjunto tabular clasificado.",
                ParametrosCSVObjetivo,
            ),
        )
        self._herramientas.registrar(
            "evaluador_modelos",
            Herramienta(
                "evaluar_baselines_cv",
                Permiso.EVALUAR_MODELO,
                herramienta_evaluar(configuracion),
                "Compara modelos baseline y Dummy mediante validación cruzada de tres folds.",
                ParametrosCSVObjetivo,
            ),
        )
        self._herramientas.registrar(
            "evaluador_modelos",
            Herramienta(
                "auditar_modelo_entrenado_csv",
                Permiso.EVALUAR_MODELO,
                herramienta_auditoria_independiente_csv(self._contexto_laboratorio_csv),
                "Recalcula métricas sobre el holdout del modelo y contrasta el informe sin modificarlo.",
                ParametrosVacios,
                timeout_segundos=configuracion.max_segundos,
            ),
        )
        self._herramientas.registrar(
            "revisor_codigo",
            Herramienta(
                "revisar_mantenibilidad_python",
                Permiso.REVISAR_CODIGO,
                herramienta_revisar_codigo(configuracion),
                "Inspecciona AST y reporta hallazgos de mantenibilidad con líneas de evidencia.",
                ParametrosVacios,
            ),
        )
        self._herramientas.registrar(
            "revisor_codigo",
            Herramienta(
                "revisar_codigo_reproducible_csv",
                Permiso.REVISAR_CODIGO,
                herramienta_revisar_codigo_csv(self._contexto_laboratorio_csv),
                "Analiza con AST el script reproducible generado; no lo ejecuta.",
                ParametrosVacios,
                timeout_segundos=configuracion.max_segundos,
            ),
        )
        self._herramientas.registrar(
            "bug_hunter",
            Herramienta(
                "auditar_codigo",
                Permiso.AUDITAR_CODIGO,
                herramienta_bug_hunter(configuracion),
                "Revisa Python y manifiestos de dependencias sin ejecutar el código.",
                ParametrosAuditoriaCodigo,
            ),
        )
        self._herramientas.registrar(
            "bug_hunter",
            Herramienta(
                "auditar_datos_bug_hunter",
                Permiso.AUDITAR_DATOS,
                herramienta_auditoria_datos(configuracion),
                "Audita calidad y señales de fuga en un CSV del proyecto.",
                ParametrosAuditoriaCSV,
            ),
        )
        self._herramientas.registrar(
            "adversarial_agent",
            Herramienta(
                "auditar_datos_adversariales",
                Permiso.AUDITAR_DATOS,
                herramienta_adversarial(configuracion),
                "Busca fuga potencial y disparidad descriptiva en un CSV del proyecto.",
                ParametrosAdversariales,
            ),
        )

    def capacidades_publicas(self) -> list[dict[str, Any]]:
        """Capacidades válidas que el supervisor puede usar para proponer un plan."""
        return self._herramientas.capacidades_publicas()

    def validar_propuesta(self, agente: str, herramienta: str, parametros: dict[str, Any]) -> dict[str, Any]:
        return self._herramientas.validar_propuesta(agente, herramienta, parametros)

    def ejecutar(
        self,
        tarea: Tarea,
        solicitud: Solicitud,
        limite_monotonic: float,
    ) -> ResultadoAgente:
        inicio = time.monotonic()
        try:
            bruto: Any = self._herramientas.invocar(
                tarea.agente,
                tarea.herramienta,
                tarea.parametros,
                aprobaciones=frozenset(solicitud.aprobaciones),
                limite_monotonic=limite_monotonic,
                registro=self._registro,
            )
            resultado = ResultadoAgente.model_validate(bruto)
            metricas = dict(resultado.metricas)
            metricas["segundos_ejecucion"] = round(time.monotonic() - inicio, 6)
            return resultado.model_copy(update={"tarea_id": tarea.id, "metricas": metricas})
        except Exception as error:
            return ResultadoAgente(
                agente=tarea.agente,
                tarea_id=tarea.id,
                estado=EstadoResultado.ERROR,
                resumen=str(redactar(f"La herramienta {tarea.herramienta} falló: {type(error).__name__}: {error}")),
                metricas={"segundos_ejecucion": round(time.monotonic() - inicio, 6)},
            )
