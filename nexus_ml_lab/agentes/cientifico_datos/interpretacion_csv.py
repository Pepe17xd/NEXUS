"""Interpretación local y explicable de objetivos descritos en lenguaje natural."""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Callable
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from ...configuracion import Configuracion
from ...datos import leer_csv_seguro
from ...llm.adaptador import ProveedorChat
from ...llm.contratos import DefinicionFuncion, DefinicionHerramienta, MensajeLLM
from ...modelos import EstadoResultado, Evidencia, ResultadoAgente
from ..ingeniero_ml.analisis_csv import TipoProblema, perfilar_csv, recomendar_problema
from ..ingeniero_ml.laboratorio_csv import ContextoLaboratorioCSV

_PALABRAS_GENERALES = frozenset(
    {
        "a", "al", "algun", "alguna", "algunas", "algunos", "analiza", "analizar", "aprender", "con",
        "como", "cual", "cuales", "cuando", "de", "del", "desarrolla", "desarrollar", "desde", "donde",
        "el", "ella", "ellas", "ellos", "en", "entrena", "entrenar", "es", "esta", "este", "estos",
        "explica", "explicar", "la", "las", "lo", "los", "mas", "mejor", "modelo", "modelos",
        "mi", "mis", "natural", "para", "por", "predice", "predecir", "prediccion", "que", "quiero",
        "realiza", "realizar", "reliable", "segun", "selecciona", "seleccionaste", "seleccionar", "si",
        "sin", "solucion", "su", "sus", "tarea", "un", "una", "unas", "uno", "unos", "utiliza",
        "utilizando", "variables", "y", "csv", "dataset", "datos", "informacion", "disponible", "estudiante",
        "estudiantes", "observacion", "observaciones", "objetivo", "confiable", "robusto", "robusta", "porques",
    }
)


class ParametrosInterpretacionCSV(BaseModel):
    """Contrato de entrada para la decisión del Científico de Datos."""

    model_config = ConfigDict(extra="forbid")

    csv: str = Field(min_length=1, max_length=500)
    objetivo: str = Field(min_length=3, max_length=4000)
    columna_objetivo: str | None = Field(default=None, max_length=200)
    confirmar_problema: str | None = Field(
        default=None,
        pattern="^(clasificacion_binaria|clasificacion_multiclase|regresion)$",
    )


class DecisionObjetivoCSV(BaseModel):
    """Decisión local respaldada por coincidencia lingüística y perfil estadístico."""

    model_config = ConfigDict(extra="forbid")

    columna_objetivo: str | None
    tipo_problema: str | None
    confianza_lexica: float = Field(ge=0.0, le=1.0)
    candidatos: list[dict[str, str | float]] = Field(default_factory=list, max_length=20)
    motivos: list[str] = Field(default_factory=list, max_length=20)
    ambiguo: bool
    fuente_decision: Literal["supervisor_local_determinista", "nemotron"] = "supervisor_local_determinista"
    tipo_confianza: Literal["lexica", "autoinformada_llm"] = "lexica"
    filas: int = Field(ge=0)
    columnas: int = Field(ge=0)


class PropuestaNemotronCSV(BaseModel):
    """Respuesta estructurada que Nemotron puede emitir al analizar el objetivo CSV."""

    model_config = ConfigDict(extra="forbid")

    columna_objetivo: str | None = Field(default=None, max_length=200)
    tipo_problema: Literal["clasificacion_binaria", "clasificacion_multiclase", "regresion"] | None = None
    confianza: float = Field(ge=0.0, le=1.0)
    razon: str = Field(min_length=3, max_length=1000)


_HERRAMIENTA_DECISION_NEMOTRON = DefinicionHerramienta(
    function=DefinicionFuncion(
        name="proponer_objetivo_csv",
        description="Elige un objetivo y tipo solo entre columnas y metadatos estructurales proporcionados.",
        parameters=PropuestaNemotronCSV.model_json_schema(),
    )
)


def _normalizar(texto: str) -> str:
    descompuesto = unicodedata.normalize("NFKD", texto.casefold())
    sin_tildes = "".join(caracter for caracter in descompuesto if not unicodedata.combining(caracter))
    return " ".join(re.findall(r"[a-z0-9]+", sin_tildes.replace("_", " ").replace("-", " ")))


def _tokens(texto: str) -> set[str]:
    return {token for token in _normalizar(texto).split() if len(token) > 1 and token not in _PALABRAS_GENERALES}


def inferir_objetivo_csv(
    datos: pd.DataFrame,
    instruccion: str,
    columna_explicita: str | None = None,
    confirmar_problema: str | None = None,
) -> DecisionObjetivoCSV:
    """Propone objetivo si la instrucción nombra una columna con margen suficiente."""
    if columna_explicita is not None:
        if columna_explicita not in datos.columns:
            raise ValueError(f"La columna objetivo declarada {columna_explicita!r} no existe en el CSV.")
        confirmar = TipoProblema(confirmar_problema) if confirmar_problema else None
        recomendacion_explicita = recomendar_problema(datos, columna_explicita, confirmar)
        return DecisionObjetivoCSV(
            columna_objetivo=columna_explicita,
            tipo_problema=(
                recomendacion_explicita.tipo_confirmado.value
                if recomendacion_explicita.tipo_confirmado
                else None
            ),
            confianza_lexica=1.0,
            candidatos=[{"columna": columna_explicita, "puntuacion": 1.0}],
            motivos=["El usuario indicó explícitamente la columna objetivo.", *recomendacion_explicita.motivos],
            ambiguo=recomendacion_explicita.confirmacion_requerida,
            filas=len(datos),
            columnas=len(datos.columns),
        )

    terminos_objetivo = _tokens(instruccion)
    perfiles = {perfil.nombre: perfil for perfil in perfilar_csv(datos)}
    candidatos: list[dict[str, str | float]] = []
    puntuados: list[tuple[float, str]] = []
    for columna in map(str, datos.columns):
        perfil_columna = perfiles[columna]
        terminos_columna = _tokens(columna)
        if not terminos_columna or perfil_columna.es_constante or perfil_columna.posible_identificador:
            continue
        coincidencia = len(terminos_columna & terminos_objetivo) / len(terminos_columna)
        if coincidencia:
            puntuados.append((coincidencia, columna))
    puntuados.sort(key=lambda elemento: (-elemento[0], elemento[1]))
    candidatos.extend(
        {"columna": nombre, "puntuacion": round(puntuacion, 4)}
        for puntuacion, nombre in puntuados[:20]
    )
    mejor = puntuados[0] if puntuados else (0.0, "")
    segundo = puntuados[1][0] if len(puntuados) > 1 else 0.0
    margen = mejor[0] - segundo
    ambiguo = mejor[0] < 0.5 or margen < 0.2
    if ambiguo:
        return DecisionObjetivoCSV(
            columna_objetivo=None,
            tipo_problema=None,
            confianza_lexica=round(mejor[0], 4),
            candidatos=candidatos,
            motivos=[
                "No hay una coincidencia semántica suficientemente distintiva entre la instrucción y las columnas.",
                f"Mejor puntuación={mejor[0]:.3f}; margen frente al siguiente candidato={margen:.3f}.",
                "No se entrenará ningún modelo hasta aclarar el objetivo.",
            ],
            ambiguo=True,
            filas=len(datos),
            columnas=len(datos.columns),
        )

    confirmar = TipoProblema(confirmar_problema) if confirmar_problema else None
    recomendacion = recomendar_problema(datos, mejor[1], confirmar)
    motivos = [
        f"La instrucción coincide con los términos de la columna {mejor[1]!r}.",
        f"La puntuación léxica es {mejor[0]:.3f} y supera al siguiente candidato por {margen:.3f}.",
        *recomendacion.motivos,
    ]
    return DecisionObjetivoCSV(
        columna_objetivo=mejor[1],
        tipo_problema=recomendacion.tipo_confirmado.value if recomendacion.tipo_confirmado else None,
        confianza_lexica=round(mejor[0], 4),
        candidatos=candidatos,
        motivos=motivos,
        ambiguo=recomendacion.confirmacion_requerida,
        filas=len(datos),
        columnas=len(datos.columns),
    )


def herramienta_interpretar_objetivo_csv(
    configuracion: Configuracion,
    contexto: ContextoLaboratorioCSV,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Lee solo el CSV autorizado, registra la decisión y no inicia entrenamiento."""

    def ejecutar(parametros: dict[str, Any]) -> dict[str, Any]:
        entrada = ParametrosInterpretacionCSV.model_validate(parametros)
        datos = leer_csv_seguro(configuracion, entrada.csv)
        proveedor = contexto.proveedor_llm
        if proveedor is None:
            decision = inferir_objetivo_csv(
                datos,
                entrada.objetivo,
                entrada.columna_objetivo,
                entrada.confirmar_problema,
            )
        else:
            decision = interpretar_objetivo_nemotron(
                proveedor,
                datos,
                entrada.objetivo,
                entrada.columna_objetivo,
            )
        contexto.registrar_decision_objetivo(entrada.csv, decision.model_dump(mode="json"))
        estado = EstadoResultado.COMPLETADO if not decision.ambiguo else EstadoResultado.NO_DISPONIBLE
        resultado = ResultadoAgente(
            agente="cientifico_datos",
            estado=estado,
            resumen=(
                f"Objetivo propuesto: {decision.columna_objetivo}; tipo: {decision.tipo_problema}."
                if not decision.ambiguo
                else (
                    "La instrucción no determina el objetivo o tipo con suficiente certeza; "
                    "se detuvo antes de entrenar."
                )
            ),
            evidencias=[
                Evidencia(
                    fuente=entrada.csv,
                    extracto=(
                        f"filas={decision.filas}; columnas={decision.columnas}; candidatos={decision.candidatos}; "
                        f"confianza={decision.confianza_lexica:.3f}"
                    ),
                ),
                *[
                    Evidencia(fuente="instrucción y perfil del CSV", extracto=motivo[:1200])
                    for motivo in decision.motivos[:10]
                ],
            ],
            metricas={
                "confianza_lexica": decision.confianza_lexica,
                "filas": decision.filas,
                "columnas": decision.columnas,
                "objetivo_identificado": decision.columna_objetivo is not None,
            },
        )
        return resultado.model_dump(mode="json")

    return ejecutar


def interpretar_objetivo_nemotron(
    proveedor: ProveedorChat,
    datos: pd.DataFrame,
    instruccion: str,
    columna_explicita: str | None = None,
) -> DecisionObjetivoCSV:
    """Envía solo instrucción y metadatos estructurales; nunca valores de filas."""
    perfiles = perfilar_csv(datos)
    contexto = {
        "instruccion": instruccion,
        "columna_explicita": columna_explicita,
        "columnas": [
            {
                "nombre": perfil.nombre,
                "tipo": perfil.tipo_detectado,
                "valores_distintos": perfil.valores_distintos,
                "fraccion_ausente": round(perfil.porcentaje_ausente, 4),
                "constante": perfil.es_constante,
                "posible_identificador": perfil.posible_identificador,
            }
            for perfil in perfiles
        ],
        "frecuencias_clases_binarias": {
            perfil.nombre: sorted(
                (int(conteo) for conteo in datos[perfil.nombre].value_counts(dropna=True).tolist()),
                reverse=True,
            )
            for perfil in perfiles
            if perfil.valores_distintos == 2
        },
    }
    respuesta = proveedor.completar(
        [
            MensajeLLM(
                role="system",
                content=(
                    "Eres el supervisor de un laboratorio ML. Selecciona el objetivo nombrado por la instrucción "
                    "solo entre los nombres de columna recibidos. Elige el tipo según el perfil, evita identificadores "
                    "y reconoce ambigüedad con columna_objetivo=null. No infieras valores de filas, métricas ni "
                    "conclusiones. confianza es una estimación propia, no calibrada. El usuario ha autorizado el "
                    "envío de la instrucción y metadatos estructurales al servicio externo de NVIDIA."
                ),
            ),
            MensajeLLM(role="user", content=json.dumps(contexto, ensure_ascii=False)),
        ],
        herramientas=[_HERRAMIENTA_DECISION_NEMOTRON],
        tool_choice={"type": "function", "function": {"name": "proponer_objetivo_csv"}},
    )
    if len(respuesta.llamadas_herramienta) != 1:
        raise ValueError("Nemotron no devolvió exactamente una propuesta de objetivo CSV.")
    propuesta = PropuestaNemotronCSV.model_validate(respuesta.llamadas_herramienta[0].argumentos)
    if columna_explicita is not None and propuesta.columna_objetivo != columna_explicita:
        raise ValueError("La propuesta de Nemotron contradice la columna objetivo explícita del usuario.")
    objetivo = propuesta.columna_objetivo
    existe = objetivo is not None and objetivo in datos.columns
    if objetivo is not None and not existe:
        objetivo = None
    ambiguo = not existe or propuesta.confianza < 0.7 or propuesta.tipo_problema is None
    motivos = [f"Nemotron: {propuesta.razon}"]
    tipo: str | None = propuesta.tipo_problema
    candidatos: list[dict[str, str | float]] = []
    if objetivo is not None:
        candidatos.append({"columna": objetivo, "puntuacion": propuesta.confianza})
        distintos = int(datos[objetivo].nunique(dropna=True))
        if tipo == "clasificacion_binaria" and distintos != 2:
            ambiguo = True
            motivos.append(f"La clasificación binaria requiere 2 etiquetas; se observaron {distintos} valores.")
        elif tipo == "clasificacion_multiclase" and distintos < 3:
            ambiguo = True
            motivos.append(f"La clasificación multiclase requiere al menos 3 etiquetas; se observaron {distintos}.")
        elif tipo == "regresion" and not pd.api.types.is_numeric_dtype(datos[objetivo]):
            ambiguo = True
            motivos.append("La columna elegida no es numérica y no cumple el contrato de regresión.")
    else:
        motivos.append("Nemotron no eligió una columna real del perfil; el entrenamiento se detendrá.")
        tipo = None
    if propuesta.confianza < 0.7:
        motivos.append("La confianza autoinformada es inferior al umbral local de 0.7.")
    if propuesta.tipo_problema is None:
        motivos.append("Nemotron no determinó un tipo de problema admitido.")
    return DecisionObjetivoCSV(
        columna_objetivo=objetivo,
        tipo_problema=tipo,
        confianza_lexica=propuesta.confianza,
        candidatos=candidatos,
        motivos=motivos,
        ambiguo=ambiguo,
        fuente_decision="nemotron",
        tipo_confianza="autoinformada_llm",
        filas=len(datos),
        columnas=len(datos.columns),
    )
