"""Auditoría adversarial independiente de datos y modelos aportados por el usuario."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import is_classifier
from sklearn.metrics import f1_score, r2_score

from ...configuracion import Configuracion
from ...datos import leer_csv_seguro
from ...modelos import EstadoResultado, Evidencia, Hallazgo, ResultadoAgente


def _detectar_fugas(datos: pd.DataFrame, objetivo: str) -> list[Hallazgo]:
    if objetivo not in datos.columns:
        raise ValueError(f"La columna objetivo {objetivo!r} no existe en el CSV.")
    hallazgos: list[Hallazgo] = []
    y = datos[objetivo]
    for columna in datos.columns:
        if columna == objetivo:
            continue
        iguales = datos[columna].equals(y)
        correlacion = None
        if pd.api.types.is_numeric_dtype(datos[columna]) and pd.api.types.is_numeric_dtype(y):
            valor = datos[[columna, objetivo]].corr().iloc[0, 1]
            if np.isfinite(valor):
                correlacion = float(valor)
        if iguales or (correlacion is not None and abs(correlacion) >= 0.9999):
            hallazgos.append(
                Hallazgo(
                    codigo="ADV_FUGA_OBJETIVO",
                    severidad="alta",
                    titulo=f"Fuga potencial del objetivo en {columna}",
                    detalle=(
                        "La columna duplica el objetivo o presenta correlación casi perfecta. "
                        "Verifique la cronología y la construcción de variables."
                    ),
                    evidencias=[
                        Evidencia(
                            fuente="DataFrame",
                            extracto=(
                                f"columna={columna}, objetivo={objetivo}, iguales={iguales}, correlacion={correlacion}"
                            ),
                        )
                    ],
                )
            )
    return hallazgos


def _disparidades_observadas(datos: pd.DataFrame, objetivo: str, grupo: str) -> tuple[list[Hallazgo], float | None]:
    if grupo not in datos.columns:
        raise ValueError(f"La columna de grupo {grupo!r} no existe en el CSV.")
    y = datos[objetivo]
    grupos = datos[grupo]
    tasas: list[tuple[str, float, int]] = []
    if y.nunique(dropna=True) <= 2:
        positivo = y.dropna().value_counts().index[0]
        for numero_grupo, indices in enumerate(grupos.groupby(grupos, dropna=False).groups.values(), start=1):
            subconjunto = y.loc[indices].dropna()
            if len(subconjunto):
                tasas.append(
                    (
                        f"grupo_{numero_grupo}",
                        float((subconjunto == positivo).mean()),
                        len(subconjunto),
                    )
                )
        medida = "tasa de la clase mayoritaria observada"
    elif pd.api.types.is_numeric_dtype(y):
        for numero_grupo, indices in enumerate(grupos.groupby(grupos, dropna=False).groups.values(), start=1):
            subconjunto = y.loc[indices].dropna()
            if len(subconjunto):
                tasas.append((f"grupo_{numero_grupo}", float(subconjunto.mean()), len(subconjunto)))
        medida = "media observada del objetivo"
    else:
        return [], None
    if len(tasas) < 2:
        return [], None
    brecha = max(tasa for _, tasa, _ in tasas) - min(tasa for _, tasa, _ in tasas)
    tabla = "; ".join(f"{valor}: {tasa:.4f} (n={n})" for valor, tasa, n in tasas[:30])
    hallazgo = Hallazgo(
        codigo="ADV_DISPARIDAD_DATOS",
        severidad="informativa" if brecha < 0.1 else "media",
        titulo="Diferencia observada entre grupos",
        detalle=(
            f"La brecha de {medida} es {brecha:.4f}. Es una señal descriptiva del conjunto, "
            "no una medición de sesgo del modelo ni una conclusión causal."
        ),
        evidencias=[Evidencia(fuente="DataFrame", extracto=tabla[:1100])],
    )
    return [hallazgo], float(brecha)


def evaluar_robustez_controlada(
    modelo: Any,
    x_prueba: pd.DataFrame,
    y_prueba: pd.Series | np.ndarray,
    *,
    x_referencia_train: pd.DataFrame | None = None,
    intensidad: float = 0.05,
    semilla: int = 42,
) -> dict[str, Any]:
    """Mide el cambio de score ante ruido gaussiano calibrado solo con train."""
    if not 0 <= intensidad <= 1:
        raise ValueError("La intensidad debe estar entre 0 y 1.")
    numericas = x_prueba.select_dtypes(include=np.number).columns
    if len(numericas) == 0:
        raise ValueError("La evaluación controlada requiere al menos una variable numérica.")
    if x_prueba.empty or len(x_prueba) != len(y_prueba):
        raise ValueError("X e y deben tener la misma cantidad de observaciones no vacías.")
    referencia = x_referencia_train if x_referencia_train is not None else x_prueba
    if x_referencia_train is not None and not set(numericas).issubset(referencia.columns):
        raise ValueError("La referencia train debe contener las variables numéricas evaluadas.")
    base, nombre_metrica = _score_adversarial(modelo, x_prueba, y_prueba)
    alterado = x_prueba.copy()
    generador = np.random.default_rng(semilla)
    escalas: list[dict[str, float | str]] = []
    for columna in numericas:
        valores = alterado[columna].to_numpy(dtype=float, na_value=np.nan)
        valores_referencia = referencia[columna].to_numpy(dtype=float, na_value=np.nan)
        escala = float(np.nanstd(valores_referencia))
        if not np.isfinite(escala) or escala == 0:
            escalas.append({"columna": str(columna), "desviacion_std_train": 0.0, "sigma_ruido": 0.0})
            continue
        sigma = intensidad * escala
        ruido = generador.normal(0.0, sigma, size=len(valores))
        alterado[columna] = valores + ruido
        escalas.append(
            {"columna": str(columna), "desviacion_std_train": escala, "sigma_ruido": float(sigma)}
        )
    if not any(float(item["sigma_ruido"]) > 0 for item in escalas):
        raise ValueError("Las variables numéricas train no presentan dispersión para aplicar ruido.")
    score_alterado, _ = _score_adversarial(modelo, alterado, y_prueba)
    caida = base - score_alterado
    return {
        "tipo_perturbacion": "ruido_gaussiano_aditivo",
        "metrica_score": nombre_metrica,
        "score_base": base,
        "score_perturbado": score_alterado,
        "caida_score": caida,
        "intensidad_ruido_std": intensidad,
        "columnas_numericas": int(len(numericas)),
        "columnas_perturbadas": escalas,
        "observaciones": int(len(x_prueba)),
        "umbral_hallazgo": 0.1,
        "umbral_severidad_alta": 0.25,
        "interpretacion_umbral": _interpretar_caida(caida),
        "calibracion_perturbacion": "desviación estándar de train" if x_referencia_train is not None else "holdout",
    }


def evaluar_generalizacion(
    modelo: Any,
    x_entrenamiento: pd.DataFrame,
    y_entrenamiento: pd.Series | np.ndarray,
    x_prueba: pd.DataFrame,
    y_prueba: pd.Series | np.ndarray,
) -> dict[str, Any]:
    """Compara el score del modelo provisto en conjuntos separados ya definidos."""
    if x_entrenamiento.empty or x_prueba.empty:
        raise ValueError("Los conjuntos de entrenamiento y prueba deben contener filas.")
    if len(x_entrenamiento) != len(y_entrenamiento) or len(x_prueba) != len(y_prueba):
        raise ValueError("Las variables y etiquetas deben tener dimensiones coincidentes.")
    score_entrenamiento, metrica = _score_adversarial(modelo, x_entrenamiento, y_entrenamiento)
    score_prueba, _ = _score_adversarial(modelo, x_prueba, y_prueba)
    return {
        "metrica_score": metrica,
        "score_entrenamiento": score_entrenamiento,
        "score_prueba": score_prueba,
        "brecha_score": score_entrenamiento - score_prueba,
        "filas_entrenamiento": int(len(x_entrenamiento)),
        "filas_prueba": int(len(x_prueba)),
    }


def evaluar_sensibilidad_extremos(
    modelo: Any,
    x_entrenamiento: pd.DataFrame,
    x_prueba: pd.DataFrame,
    y_prueba: pd.Series | np.ndarray,
    *,
    fraccion: float = 0.05,
    multiplicador_iqr: float = 10.0,
    max_columnas: int = 20,
) -> dict[str, Any]:
    """Inyecta valores extremos al holdout usando estadísticos calculados solo en train."""
    if not 0 < fraccion <= 1 or multiplicador_iqr <= 0 or max_columnas < 1:
        raise ValueError("Los límites de la prueba de extremos deben ser positivos y acotados.")
    numericas = [
        str(columna)
        for columna in x_prueba.select_dtypes(include=np.number).columns
        if columna in x_entrenamiento.columns
    ][:max_columnas]
    if not numericas or x_prueba.empty or len(x_prueba) != len(y_prueba):
        raise ValueError("La prueba de extremos requiere columnas numéricas y un holdout no vacío.")
    base, nombre_metrica = _score_adversarial(modelo, x_prueba, y_prueba)
    filas_alteradas = max(1, math.ceil(len(x_prueba) * fraccion))
    puntuaciones: list[dict[str, float | int | str]] = []
    for columna in numericas:
        valores_train = x_entrenamiento[columna].to_numpy(dtype=float, na_value=np.nan)
        finitos = valores_train[np.isfinite(valores_train)]
        if not len(finitos):
            continue
        p25, mediana, p75 = np.quantile(finitos, [0.25, 0.5, 0.75]).tolist()
        escala = float(p75 - p25)
        if escala <= 0:
            escala = float(np.std(finitos))
        if not np.isfinite(escala) or escala <= 0:
            continue
        for direccion, signo in (("inferior", -1.0), ("superior", 1.0)):
            valor_extremo = float(mediana + signo * multiplicador_iqr * escala)
            alterado = x_prueba.copy(deep=True)
            alterado[columna] = pd.to_numeric(alterado[columna], errors="coerce").astype(float)
            alterado.loc[alterado.index[:filas_alteradas], columna] = valor_extremo
            score_extremo, _ = _score_adversarial(modelo, alterado, y_prueba)
            puntuaciones.append(
                {
                    "columna": columna,
                    "direccion": direccion,
                    "score_base": base,
                    "score_perturbado": score_extremo,
                    "caida_score": base - score_extremo,
                    "mediana_train": float(mediana),
                    "iqr_train": float(escala),
                    "valor_extremo": valor_extremo,
                }
            )
    if not puntuaciones:
        raise ValueError("Las columnas numéricas no tienen dispersión suficiente para inyectar extremos.")
    peor = min(puntuaciones, key=lambda resultado: float(resultado["score_perturbado"]))
    caida = base - float(peor["score_perturbado"])
    return {
        "tipo_perturbacion": "inyeccion_univariada_valores_extremos",
        "metrica_score": nombre_metrica,
        "score_base": base,
        "score_extremos": float(peor["score_perturbado"]),
        "caida_score": caida,
        "columna_peor_caso": peor["columna"],
        "direccion_peor_caso": peor["direccion"],
        "resultados_por_columna": puntuaciones,
        "columnas_evaluadas": int(len(numericas)),
        "direcciones_probadas": ["inferior", "superior"],
        "filas_alteradas_por_columna": int(filas_alteradas),
        "fraccion_holdout": float(fraccion),
        "multiplicador_iqr": float(multiplicador_iqr),
        "umbral_hallazgo": 0.1,
        "umbral_severidad_alta": 0.25,
        "interpretacion_umbral": _interpretar_caida(caida),
    }


def _interpretar_caida(caida: float) -> str:
    """Expresa umbrales heurísticos en puntos absolutos de score, no como significancia estadística."""
    if not np.isfinite(caida):
        return "resultado_no_finito"
    if caida <= 0:
        return "sin_caida_observada"
    if caida < 0.1:
        return "caida_menor_que_umbral_informativo"
    if caida < 0.25:
        return "caida_alcanza_umbral_informativo"
    return "caida_alcanza_umbral_alto"


def _score_adversarial(modelo: Any, x: pd.DataFrame, y: pd.Series | np.ndarray) -> tuple[float, str]:
    """Usa F1 macro en clasificación y R² en regresión, en línea con el informe de evaluación."""
    predicciones = modelo.predict(x)
    if is_classifier(modelo):
        valor = float(f1_score(y, predicciones, average="macro", zero_division=0))
        nombre = "f1_macro"
    else:
        valor = float(r2_score(y, np.asarray(predicciones, dtype=float)))
        nombre = "r2"
    if not np.isfinite(valor):
        raise ValueError("La métrica adversarial produjo un valor no finito.")
    return valor, nombre


def auditar_datos(
    datos: pd.DataFrame,
    objetivo: str | None,
    grupo: str | None = None,
    *,
    modelo: Any | None = None,
    x_entrenamiento: pd.DataFrame | None = None,
    y_entrenamiento: pd.Series | np.ndarray | None = None,
    x_prueba: pd.DataFrame | None = None,
    y_prueba: pd.Series | np.ndarray | None = None,
    semilla: int = 42,
) -> ResultadoAgente:
    hallazgos: list[Hallazgo] = []
    brecha: float | None = None
    if objetivo:
        hallazgos.extend(_detectar_fugas(datos, objetivo))
        if grupo:
            diferencias, brecha = _disparidades_observadas(datos, objetivo, grupo)
            hallazgos.extend(diferencias)
    modelo_disponible = False
    brecha_generalizacion: float | None = None
    if (
        modelo is not None
        and x_entrenamiento is not None
        and y_entrenamiento is not None
        and x_prueba is not None
        and y_prueba is not None
    ):
        generalizacion = evaluar_generalizacion(modelo, x_entrenamiento, y_entrenamiento, x_prueba, y_prueba)
        brecha_generalizacion = float(generalizacion["brecha_score"])
        modelo_disponible = True
        if brecha_generalizacion > 0.2:
            hallazgos.append(
                Hallazgo(
                    codigo="ADV_BRECHA_GENERALIZACION",
                    severidad="alta" if brecha_generalizacion > 0.4 else "media",
                    titulo="Brecha entre puntuaciones de entrenamiento y prueba",
                    detalle=(
                        f"El score de entrenamiento superó al score de prueba por {brecha_generalizacion:.4f}. "
                        "Es una señal de posible sobreajuste que requiere interpretación."
                    ),
                    evidencias=[
                        Evidencia(
                            fuente="particiones del modelo",
                            extracto=(
                                f"train={generalizacion['score_entrenamiento']:.4f}; "
                                f"test={generalizacion['score_prueba']:.4f}; "
                                f"filas_train={generalizacion['filas_entrenamiento']}; "
                                f"filas_test={generalizacion['filas_prueba']}"
                            ),
                        )
                    ],
                )
            )
    else:
        hallazgos.append(
            Hallazgo(
                codigo="ADV_MODELO_NO_PROVISTO",
                severidad="informativa",
                titulo="La robustez del modelo no se midió en esta ejecución",
                detalle=(
                    "La auditoría recibió datos, pero no el modelo y las particiones necesarios para medir "
                    "generalización."
                ),
                evidencias=[
                    Evidencia(
                        fuente="configuración de ejecución",
                        extracto="No se proporcionaron el estimador entrenado y ambas particiones.",
                    )
                ],
            )
        )
    return ResultadoAgente(
        agente="adversarial_agent",
        estado=EstadoResultado.COMPLETADO,
        resumen=(
            f"Auditoría adversarial de datos terminada: {len(hallazgos)} observaciones; "
            f"modelo evaluado={modelo_disponible}."
        ),
        hallazgos=hallazgos,
        evidencias=[evidencia for hallazgo in hallazgos for evidencia in hallazgo.evidencias],
        metricas={
            "filas": int(len(datos)),
            "columnas": int(len(datos.columns)),
            "objetivo_declarado": objetivo or "",
            "grupo_declarado": grupo or "",
            "brecha_observada": brecha,
            "modelo_evaluado": modelo_disponible,
            "brecha_generalizacion": brecha_generalizacion,
            "score_entrenamiento": (float(generalizacion["score_entrenamiento"]) if modelo_disponible else None),
            "score_prueba": float(generalizacion["score_prueba"]) if modelo_disponible else None,
            "filas_entrenamiento": (int(generalizacion["filas_entrenamiento"]) if modelo_disponible else None),
            "filas_prueba": int(generalizacion["filas_prueba"]) if modelo_disponible else None,
        },
    )


def herramienta_adversarial(
    configuracion: Configuracion,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def ejecutar(parametros: dict[str, Any]) -> dict[str, Any]:
        ruta = parametros.get("csv")
        if not isinstance(ruta, str) or not ruta:
            return ResultadoAgente(
                agente="adversarial_agent",
                estado=EstadoResultado.SIN_EVIDENCIA,
                resumen="No se proporcionó un CSV; el agente no inventará resultados de robustez o sesgo.",
            ).model_dump(mode="json")
        datos = leer_csv_seguro(configuracion, ruta)
        objetivo = parametros.get("columna_objetivo")
        grupo = parametros.get("columna_grupo")
        return auditar_datos(
            datos,
            str(objetivo) if objetivo else None,
            str(grupo) if grupo else None,
        ).model_dump(mode="json")

    return ejecutar
