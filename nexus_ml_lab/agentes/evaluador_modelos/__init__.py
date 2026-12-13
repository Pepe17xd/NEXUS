"""Evaluación comparativa de modelos controlados con validación cruzada."""

from __future__ import annotations

import ast
import hashlib
import json
import time
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, cross_validate
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from threadpoolctl import threadpool_limits

from ...configuracion import Configuracion
from ...datos import leer_csv_seguro
from ...modelos import EstadoResultado, Evidencia, Hallazgo, ResultadoAgente
from ..utilidades_tabulares import pipeline_clasificacion, preparar_variables_numericas

if TYPE_CHECKING:
    from ..ingeniero_ml.laboratorio_csv import ContextoLaboratorioCSV


_ESTIMADORES_EVALUACION: dict[str, type[BaseEstimator]] = {
    clase.__name__: clase
    for clase in (
        LinearRegression,
        LogisticRegression,
        Ridge,
        Lasso,
        DecisionTreeClassifier,
        DecisionTreeRegressor,
        RandomForestClassifier,
        RandomForestRegressor,
        ExtraTreesClassifier,
        ExtraTreesRegressor,
        GradientBoostingClassifier,
        GradientBoostingRegressor,
        KNeighborsClassifier,
        KNeighborsRegressor,
        MLPClassifier,
        MLPRegressor,
    )
}


def _normalizar_json(valor: Any) -> Any:
    """Reduce valores NumPy a estructuras comparables sin ejecutar objetos."""
    if isinstance(valor, dict):
        return {str(clave): _normalizar_json(dato) for clave, dato in valor.items()}
    if isinstance(valor, (list, tuple)):
        return [_normalizar_json(dato) for dato in valor]
    if isinstance(valor, np.ndarray):
        return _normalizar_json(valor.tolist())
    if isinstance(valor, np.generic):
        return _normalizar_json(valor.item())
    return valor


def _leer_metadatos_reproduccion(ruta: Path) -> dict[str, Any]:
    """Extrae un literal AST del script; nunca importa ni ejecuta el archivo."""
    arbol = ast.parse(ruta.read_text(encoding="utf-8"), filename=str(ruta))
    for nodo in ast.walk(arbol):
        if (
            isinstance(nodo, ast.AnnAssign)
            and isinstance(nodo.target, ast.Name)
            and nodo.target.id == "METADATOS"
            and nodo.value is not None
        ):
            valor = ast.literal_eval(nodo.value)
            if isinstance(valor, dict):
                return valor
        if isinstance(nodo, ast.Assign) and any(
            isinstance(destino, ast.Name) and destino.id == "METADATOS" for destino in nodo.targets
        ):
            valor = ast.literal_eval(nodo.value)
            if isinstance(valor, dict):
                return valor
    raise ValueError("reproducir.py no contiene metadatos literales verificables.")


def _crear_pipeline_independiente(
    clase: str,
    parametros: dict[str, Any],
    numericas: list[str],
    categoricas: list[str],
) -> Pipeline:
    """Construye candidatos con una lista permitida propia del evaluador."""
    estimador = _ESTIMADORES_EVALUACION.get(clase)
    if estimador is None:
        raise ValueError(f"El estimador {clase!r} no pertenece a la lista permitida del evaluador.")
    transformadores: list[tuple[str, Pipeline, list[str]]] = []
    if numericas:
        transformadores.append(
            (
                "numericas",
                Pipeline(
                    [
                        ("imputador", SimpleImputer(strategy="median", keep_empty_features=True)),
                        ("escalador", MinMaxScaler(clip=True)),
                    ]
                ),
                numericas,
            )
        )
    if categoricas:
        transformadores.append(
            (
                "categoricas",
                Pipeline(
                    [
                        ("imputador", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
                        ("codificador", OneHotEncoder(handle_unknown="ignore", max_categories=30)),
                    ]
                ),
                categoricas,
            )
        )
    preprocesamiento = ColumnTransformer(transformadores, remainder="drop", sparse_threshold=0.3)
    return Pipeline([("preprocesamiento", preprocesamiento), ("estimador", estimador(**parametros))])


def _validar_ajuste_train(modelo: Pipeline, x_train: pd.DataFrame, estado_json: dict[str, Any]) -> list[str]:
    """Comprueba que las estadísticas ajustadas coinciden con train, no con el holdout."""
    discrepancias: list[str] = []
    preprocesamiento = modelo.named_steps.get("preprocesamiento")
    if not isinstance(preprocesamiento, ColumnTransformer):
        return ["El modelo no contiene el ColumnTransformer esperado."]
    guardados = {
        str(item.get("nombre")): item
        for item in (estado_json.get("preprocesamiento") or {}).get("transformadores", [])
    }
    encontrados: set[str] = set()
    for nombre, tuberia, columnas_crudas in preprocesamiento.transformers_:
        if nombre == "remainder" or isinstance(tuberia, str):
            continue
        columnas = [str(columna) for columna in columnas_crudas]
        encontrados.add(str(nombre))
        if not isinstance(tuberia, Pipeline) or "imputador" not in tuberia.named_steps:
            discrepancias.append(f"Transformador {nombre} sin imputador de pipeline verificable.")
            continue
        imputador = tuberia.named_steps["imputador"]
        referencia = guardados.get(str(nombre))
        if referencia is None or referencia.get("columnas") != columnas:
            discrepancias.append(f"El estado JSON no coincide con las columnas del transformador {nombre}.")
            continue
        if nombre == "numericas":
            if not np.allclose(
                np.asarray(referencia.get("valores_imputacion"), dtype=float),
                np.asarray(imputador.statistics_, dtype=float),
                rtol=0,
                atol=1e-12,
                equal_nan=True,
            ):
                discrepancias.append("La imputación exportada no coincide con la del pipeline numérico.")
            datos = x_train[columnas].to_numpy(dtype=float, na_value=np.nan)
            medianas = np.nanmedian(datos, axis=0)
            if not np.allclose(imputador.statistics_, medianas, rtol=0, atol=1e-12, equal_nan=True):
                discrepancias.append("La mediana numérica ajustada no coincide con la mediana de train.")
            escalador = tuberia.named_steps.get("escalador")
            if not isinstance(escalador, MinMaxScaler) or not escalador.clip:
                discrepancias.append("El pipeline numérico no usa MinMaxScaler(clip=True).")
                continue
            imputados = np.where(np.isnan(datos), imputador.statistics_, datos)
            if not np.allclose(escalador.data_min_, np.min(imputados, axis=0), rtol=0, atol=1e-12):
                discrepancias.append("Los mínimos del escalador no proceden exclusivamente de train.")
            if not np.allclose(escalador.data_max_, np.max(imputados, axis=0), rtol=0, atol=1e-12):
                discrepancias.append("Los máximos del escalador no proceden exclusivamente de train.")
            if not np.all(np.asarray(escalador.n_samples_seen_) == len(x_train)):
                discrepancias.append("El escalador no registra exactamente las filas de train.")
            if not np.allclose(referencia.get("minimos_ajuste"), escalador.data_min_, rtol=0, atol=1e-12):
                discrepancias.append("Los mínimos del escalador en modelo.json no coinciden.")
            if not np.allclose(referencia.get("maximos_ajuste"), escalador.data_max_, rtol=0, atol=1e-12):
                discrepancias.append("Los máximos del escalador en modelo.json no coinciden.")
        elif nombre == "categoricas":
            if _normalizar_json(referencia.get("valores_imputacion")) != _normalizar_json(imputador.statistics_):
                discrepancias.append("La imputación exportada no coincide con la del pipeline categórico.")
            codificador = tuberia.named_steps.get("codificador")
            if not isinstance(codificador, OneHotEncoder):
                discrepancias.append("El pipeline categórico no contiene OneHotEncoder.")
                continue
            datos = x_train[columnas].astype(object)
            imputados = datos.fillna(dict(zip(columnas, imputador.statistics_, strict=True)))
            for indice, columna in enumerate(columnas):
                observadas = set(imputados[columna].dropna().tolist())
                aprendidas = set(codificador.categories_[indice].tolist())
                if observadas != aprendidas:
                    discrepancias.append(f"Las categorías de {columna} no coinciden con las aprendidas solo en train.")
            if _normalizar_json(referencia.get("categorias")) != _normalizar_json(codificador.categories_):
                discrepancias.append(f"Las categorías exportadas de {nombre} no coinciden con el pipeline.")
    if encontrados != set(guardados):
        discrepancias.append("Los transformadores del pipeline y modelo.json no son los mismos.")
    estimador = modelo.named_steps.get("estimador")
    estado_estimador = estado_json.get("estimador") or {}
    if estimador is None or estado_estimador.get("clase") != type(estimador).__name__:
        discrepancias.append("La clase del estimador de modelo.json no coincide con el estimador ajustado.")
    elif _normalizar_json(estado_estimador.get("parametros")) != _normalizar_json(estimador.get_params(deep=False)):
        discrepancias.append("Los parámetros del estimador de modelo.json no coinciden con el modelo ajustado.")
    return discrepancias


def _validar_seleccion_cv_independiente(
    sesion: Any,
    experimentos: list[dict[str, Any]],
    tipo: str,
    numericas: list[str],
    categoricas: list[str],
    semilla: int,
    particion: dict[str, Any],
) -> tuple[list[str], dict[str, Any]]:
    """Repite la comparación CV sobre train con una fábrica independiente y lista permitida."""
    x_train = sesion.x_entrenamiento
    y_train = sesion.y_entrenamiento
    if x_train is None or y_train is None or not experimentos:
        return ["No hay train y candidatos suficientes para volver a verificar la selección CV."], {}
    esperado_splitter = "KFold" if tipo == "regresion" else "StratifiedKFold"
    puntuacion_esperada = "neg_mean_absolute_error" if tipo == "regresion" else "f1_macro"
    discrepancias: list[str] = []
    if particion.get("cv_splitter") != esperado_splitter or particion.get("cv_scoring") != puntuacion_esperada:
        discrepancias.append("El splitter o la métrica CV configurados no corresponden al tipo de problema.")
    if particion.get("cv_random_state") != semilla or particion.get("random_state") != semilla:
        discrepancias.append("Las semillas de la partición y la validación cruzada no coinciden.")
    n_splits = particion.get("cv_folds")
    if not isinstance(n_splits, int) or n_splits < 2:
        return [*discrepancias, "El número de folds de la configuración es inválido."], {}
    n_splits_esperado = min(
        3,
        int(y_train.value_counts().min()) if esperado_splitter == "StratifiedKFold" else len(x_train),
    )
    if n_splits != n_splits_esperado:
        discrepancias.append("La cantidad de folds registrada no coincide con los datos de train.")
    if esperado_splitter == "StratifiedKFold":
        pliegues: Any = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=semilla)
    else:
        pliegues = KFold(n_splits=n_splits, shuffle=True, random_state=semilla)
    puntuacion = puntuacion_esperada
    resultados_cv: list[dict[str, Any]] = []
    inicio = time.monotonic()
    presupuesto = float((sesion.reporte.get("configuracion_experimento") or {}).get("presupuesto_segundos", 30.0))
    limite = inicio + max(presupuesto, 0.1)
    with threadpool_limits(limits=1):
        for experimento in experimentos:
            nombre = str(experimento.get("modelo"))
            if time.monotonic() >= limite:
                discrepancias.append(
                    "La validación cruzada independiente agotó el presupuesto temporal "
                    "antes de completar candidatos."
                )
                break
            avisos: list[dict[str, str]] = []
            try:
                with warnings.catch_warnings(record=True) as capturados:
                    warnings.simplefilter("always")
                    pipeline = _crear_pipeline_independiente(
                        str(experimento.get("clase_estimador")),
                        dict(experimento.get("parametros") or {}),
                        numericas,
                        categoricas,
                    )
                    puntuaciones = cross_val_score(
                        pipeline,
                        x_train,
                        y_train,
                        cv=pliegues,
                        scoring=puntuacion,
                        n_jobs=1,
                        error_score="raise",
                    )
                    avisos = [
                        {"tipo": type(aviso.message).__name__, "detalle": str(aviso.message)[:300]}
                        for aviso in capturados
                    ]
            except Exception as error:
                discrepancias.append(f"No se pudo repetir CV de {nombre}: {type(error).__name__}.")
                continue
            if not np.isfinite(puntuaciones).all():
                discrepancias.append(f"La repetición CV de {nombre} produjo puntuaciones no finitas.")
                continue
            media = float(np.mean(puntuaciones))
            desviacion = float(np.std(puntuaciones))
            metricas_registradas = experimento.get("metricas_cv") or {}
            if not np.isclose(media, float(metricas_registradas.get("media", float("nan"))), rtol=1e-8, atol=1e-10):
                discrepancias.append(f"La media CV de {nombre} difiere al recalcularla independientemente.")
            if not np.isclose(
                desviacion,
                float(metricas_registradas.get("desviacion", float("nan"))),
                rtol=1e-8,
                atol=1e-10,
            ):
                discrepancias.append(f"La desviación CV de {nombre} difiere al recalcularla independientemente.")
            if metricas_registradas.get("puntuacion") != puntuacion:
                discrepancias.append(f"La métrica CV declarada para {nombre} no corresponde al tipo de problema.")
            resultados_cv.append(
                {
                    "modelo": nombre,
                    "media_recalculada": media,
                    "desviacion_recalculada": desviacion,
                    "advertencias": avisos,
                }
            )
    if len(resultados_cv) != len(experimentos):
        discrepancias.append("No todos los candidatos completaron la validación cruzada independiente.")
    ganador = max(resultados_cv, key=lambda item: item["media_recalculada"], default=None)
    return discrepancias, {
        "métrica": puntuacion,
        "candidatos_recalculados": resultados_cv,
        "ganador_recalculado": ganador.get("modelo") if ganador else None,
        "segundos": round(time.monotonic() - inicio, 6),
        "presupuesto_segundos": presupuesto,
    }


def evaluar_baselines(datos: pd.DataFrame, objetivo: str) -> ResultadoAgente:
    """Compara un estimador baseline con Dummy mediante CV reproducible."""
    x, y, clasificacion = preparar_variables_numericas(datos, objetivo)
    if clasificacion:
        if int(y.value_counts().min()) < 3:
            raise ValueError("La evaluación estratificada de tres folds requiere tres filas por clase.")
        particion = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        estimadores: dict[str, Any] = {
            "modelo": pipeline_clasificacion(),
            "dummy": DummyClassifier(strategy="most_frequent"),
        }
        puntuaciones = {"balanced_accuracy": "balanced_accuracy", "f1_macro": "f1_macro"}
    else:
        particion = KFold(n_splits=3, shuffle=True, random_state=42)
        estimadores = {
            "modelo": Pipeline(
                [
                    ("imputador", SimpleImputer(strategy="median")),
                    (
                        "modelo",
                        RandomForestRegressor(n_estimators=100, max_depth=8, n_jobs=1, random_state=42),
                    ),
                ]
            ),
            "dummy": DummyRegressor(strategy="mean"),
        }
        puntuaciones = {"r2": "r2", "mae": "neg_mean_absolute_error"}
    metricas: dict[str, float | int | str | bool | None] = {
        "tipo_problema": "clasificacion" if clasificacion else "regresion",
        "folds": 3,
        "filas": int(len(x)),
    }
    evidencia: list[Evidencia] = []
    for nombre, estimador in estimadores.items():
        resultado = cross_validate(
            estimador,
            x,
            y,
            scoring=puntuaciones,
            cv=particion,
            n_jobs=1,
            error_score="raise",
        )
        for metrica in puntuaciones:
            valores = np.asarray(resultado[f"test_{metrica}"], dtype=float)
            media = float(np.mean(valores))
            if not clasificacion and metrica == "mae":
                media = -media
            if not np.isfinite(media):
                raise ValueError(f"La métrica {metrica} de {nombre} no es finita.")
            clave = f"{nombre}_{metrica}"
            metricas[clave] = media
            evidencia.append(
                Evidencia(
                    fuente="validación cruzada de 3 folds",
                    extracto=(
                        f"estimador={nombre}; métrica={metrica}; media={media:.5f}; "
                        f"desviación={float(np.std(valores)):.5f}"
                    ),
                )
            )
    return ResultadoAgente(
        agente="evaluador_modelos",
        estado=EstadoResultado.COMPLETADO,
        resumen="La comparación de baseline y Dummy se completó con tres folds y semilla fija.",
        evidencias=evidencia,
        metricas=metricas,
    )


def herramienta_evaluar(configuracion: Configuracion) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def ejecutar(parametros: dict[str, Any]) -> dict[str, Any]:
        ruta = parametros.get("csv")
        objetivo = parametros.get("columna_objetivo")
        if not isinstance(ruta, str) or not isinstance(objetivo, str):
            raise ValueError("La evaluación requiere CSV y columna objetivo declarados.")
        return evaluar_baselines(leer_csv_seguro(configuracion, ruta), objetivo).model_dump(mode="json")

    return ejecutar


def herramienta_auditoria_independiente_csv(
    contexto: ContextoLaboratorioCSV,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Recalcula holdout del modelo ya ajustado y contrasta las cifras del informe."""

    def ejecutar(_: dict[str, Any]) -> dict[str, Any]:
        sesion = contexto.sesion
        if (
            sesion is None
            or sesion.modelo is None
            or sesion.x_entrenamiento is None
            or sesion.y_entrenamiento is None
            or sesion.x_prueba is None
            or sesion.y_prueba is None
        ):
            raise ValueError("No existe un modelo entrenado y un holdout verificable.")
        objetivo = sesion.reporte.get("objetivo") or {}
        tipo = objetivo.get("tipo_confirmado")
        y_real = sesion.y_prueba
        predicciones = np.asarray(sesion.modelo.predict(sesion.x_prueba))
        if len(predicciones) != len(y_real) or (
            np.issubdtype(predicciones.dtype, np.number) and not np.isfinite(predicciones.astype(float)).all()
        ):
            raise ValueError("El modelo produjo predicciones incompletas o no finitas.")
        calculadas: dict[str, Any]
        if tipo == "regresion":
            reales = y_real.to_numpy(dtype=float)
            estimadas = np.asarray(predicciones, dtype=float)
            mse = float(mean_squared_error(reales, estimadas))
            calculadas = {
                "mae": float(mean_absolute_error(reales, estimadas)),
                "mse": mse,
                "rmse": float(np.sqrt(mse)),
                "r2": float(r2_score(reales, estimadas)),
            }
        else:
            reales = y_real.to_numpy()
            calculadas = {
                "accuracy": float(accuracy_score(reales, predicciones)),
                "precision_macro": float(precision_score(reales, predicciones, average="macro", zero_division=0)),
                "recall_macro": float(recall_score(reales, predicciones, average="macro", zero_division=0)),
                "f1_macro": float(f1_score(reales, predicciones, average="macro", zero_division=0)),
                "matriz_confusion": confusion_matrix(reales, predicciones).tolist(),
            }
            estimador = sesion.modelo.named_steps["estimador"]
            if hasattr(estimador, "predict_proba"):
                probabilidades = np.asarray(sesion.modelo.predict_proba(sesion.x_prueba), dtype=float)
                clases = np.asarray(estimador.classes_)
                areas_precision_recall: list[float] = []
                for indice, clase in enumerate(clases):
                    binario = reales == clase
                    if not np.any(binario) or np.all(binario):
                        continue
                    precision, recall, _ = precision_recall_curve(binario, probabilidades[:, indice])
                    areas_precision_recall.append(float(auc(recall[::-1], precision[::-1])))
                if len(areas_precision_recall) == len(clases):
                    calculadas["pr_auc_macro"] = float(np.mean(areas_precision_recall))
                try:
                    if len(clases) == 2:
                        calculadas["roc_auc"] = float(roc_auc_score(reales, probabilidades[:, 1]))
                    elif len(np.unique(reales)) == len(clases):
                        calculadas["roc_auc_ovr_macro"] = float(
                            roc_auc_score(reales, probabilidades, multi_class="ovr", average="macro", labels=clases)
                        )
                except ValueError:
                    pass
        informadas = sesion.reporte.get("metricas_holdout") or {}
        discrepancias: list[str] = []
        for clave, valor in calculadas.items():
            guardada = informadas.get(clave)
            coincide = (
                np.allclose(np.asarray(guardada), np.asarray(valor), rtol=1e-10, atol=1e-12)
                if isinstance(valor, list)
                else isinstance(guardada, (int, float))
                and np.isclose(float(guardada), float(valor), rtol=1e-10, atol=1e-12)
            )
            if not coincide:
                discrepancias.append(f"{clave}: registrada={guardada!r}; recalculada={valor!r}")
        if sesion.reporte.get("preprocesamiento", {}).get("separacion", "").find("antes de selección") < 0:
            discrepancias.append("No hay evidencia en el registro de que el holdout se separó antes de la selección.")
        if not sesion.reporte.get("identificador_dataset_sha256"):
            discrepancias.append("Falta la huella del dataset en el informe.")
        filas_registradas = sesion.reporte.get("preprocesamiento", {}).get("filas_utilizables")
        if filas_registradas != len(sesion.x_entrenamiento) + len(sesion.x_prueba):
            discrepancias.append("Los tamaños registrados de train y holdout no reconstruyen las filas utilizables.")
        if set(sesion.x_entrenamiento.index) & set(sesion.x_prueba.index):
            discrepancias.append("Hay índices compartidos entre train y holdout.")
        if sesion.modelo.n_features_in_ != sesion.x_entrenamiento.shape[1]:
            discrepancias.append("El pipeline se ajustó con una cantidad de columnas distinta de train.")
        if objetivo.get("columna_objetivo") in sesion.x_entrenamiento.columns:
            discrepancias.append("La variable objetivo aparece como predictor en train.")
        configuracion = sesion.reporte.get("configuracion_experimento") or {}
        if configuracion.get("limite_hilos_numericos") != 1:
            discrepancias.append("El límite de hilos numéricos no está registrado como un hilo.")
        total_filas = len(sesion.y_entrenamiento) + len(sesion.y_prueba)
        particion_configurada = configuracion.get("particion") or {}
        cantidad_clases = len(pd.concat([sesion.y_entrenamiento, sesion.y_prueba]).unique())
        test_size_esperado = max(0.25, cantidad_clases / total_filas) if tipo != "regresion" else 0.25
        test_size_configurada = particion_configurada.get("test_size")
        if (
            not isinstance(test_size_configurada, (int, float))
            or not np.isclose(float(test_size_configurada), test_size_esperado)
            or int(np.ceil(total_filas * test_size_esperado)) != len(sesion.y_prueba)
        ):
            discrepancias.append("El tamaño holdout registrado no coincide con la regla de partición reproducible.")
        if particion_configurada.get("estratificada") != (tipo != "regresion"):
            discrepancias.append("La configuración de estratificación no coincide con el tipo de problema.")
        experimentos = [
            item for item in sesion.reporte.get("experimentos", []) if item.get("estado") == "completado"
        ]
        seleccionado = sesion.reporte.get("modelo_seleccionado") or {}
        preparacion = sesion.reporte.get("preprocesamiento") or {}
        cv_discrepancias, cv_independiente = _validar_seleccion_cv_independiente(
            sesion,
            experimentos,
            str(tipo),
            list(preparacion.get("predictores_numericos", [])),
            list(preparacion.get("predictores_categoricos", [])),
            int(configuracion.get("semilla", sesion.semilla)),
            dict(configuracion.get("particion") or {}),
        )
        discrepancias.extend(cv_discrepancias)
        if cv_independiente.get("ganador_recalculado") != seleccionado.get("nombre"):
            discrepancias.append(
                "El modelo seleccionado no coincide con el ganador de la CV recalculada independientemente."
            )
        candidato_seleccionado = next(
            (item for item in experimentos if item.get("modelo") == seleccionado.get("nombre")), None
        )
        estimador_ajustado = sesion.modelo.named_steps.get("estimador")
        if candidato_seleccionado is None or estimador_ajustado is None:
            discrepancias.append("El estimador ajustado no corresponde a un candidato completado.")
        else:
            if seleccionado.get("clase_estimador") != type(estimador_ajustado).__name__:
                discrepancias.append("La clase del estimador seleccionado no coincide con el pipeline ajustado.")
            if _normalizar_json(seleccionado.get("parametros")) != _normalizar_json(
                estimador_ajustado.get_params(deep=False)
            ):
                discrepancias.append(
                    "Los parámetros declarados para el ganador no coinciden con el estimador ajustado."
                )
            if _normalizar_json(candidato_seleccionado.get("parametros")) != _normalizar_json(
                estimador_ajustado.get_params(deep=False)
            ):
                discrepancias.append("Los parámetros CV del candidato ganador no coinciden con el estimador ajustado.")
        exportacion = sesion.reporte.get("exportacion") or {}
        archivos_artefacto = {
            "modelo.json": exportacion.get("sha256"),
            "modelo.joblib": (exportacion.get("modelo_entrenado") or {}).get("sha256"),
            "reproducir.py": (exportacion.get("codigo_reproducible") or {}).get("sha256"),
        }
        integridad_artefactos: dict[str, bool] = {}
        for nombre, esperado in archivos_artefacto.items():
            ruta = sesion.directorio_experimento / nombre
            valido_archivo = (
                isinstance(esperado, str)
                and ruta.is_file()
                and not ruta.is_symlink()
                and hashlib.sha256(Path(ruta).read_bytes()).hexdigest() == esperado
            )
            integridad_artefactos[nombre] = valido_archivo
            if not valido_archivo:
                discrepancias.append(f"El artefacto {nombre} falta o su SHA-256 difiere del manifiesto.")
        versiones = configuracion.get("versiones", {})
        if not versiones or configuracion.get("semilla") is None or not versiones.get("threadpoolctl"):
            discrepancias.append("Falta la versión de dependencias o la semilla para reproducir el experimento.")
        requeridas = {
            "numpy": versiones.get("numpy"),
            "pandas": versiones.get("pandas"),
            "scikit-learn": versiones.get("scikit_learn"),
            "joblib": versiones.get("joblib"),
            "threadpoolctl": versiones.get("threadpoolctl"),
        }
        contenido_requisitos = "# Versiones registradas al entrenar el modelo\n" + "\n".join(
            f"{nombre}=={version}" for nombre, version in sorted(requeridas.items())
        ) + "\n"
        ruta_requisitos = sesion.directorio_experimento / "requirements.txt"
        requisitos_coinciden = (
            ruta_requisitos.is_file()
            and not ruta_requisitos.is_symlink()
            and ruta_requisitos.read_text(encoding="utf-8") == contenido_requisitos
        )
        if not requisitos_coinciden:
            discrepancias.append("requirements.txt no fija exactamente las versiones registradas del experimento.")
        integridad_artefactos["requirements.txt"] = requisitos_coinciden
        estado_modelo: dict[str, Any] = {}
        ajuste_discrepancias: list[str] = []
        ruta_estado = sesion.directorio_experimento / "modelo.json"
        try:
            estado_modelo = json.loads(ruta_estado.read_text(encoding="utf-8"))
            if (
                estado_modelo.get("no_ejecutable") is not True
                or estado_modelo.get("dataset_sha256") != sesion.reporte.get("identificador_dataset_sha256")
                or estado_modelo.get("columna_objetivo") != objetivo.get("columna_objetivo")
                or estado_modelo.get("tipo_problema") != tipo
                or estado_modelo.get("semilla") != configuracion.get("semilla")
            ):
                discrepancias.append(
                    "El estado JSON data-only no coincide con dataset, objetivo, tipo o semilla del informe."
                )
            versiones_estado = estado_modelo.get("versiones") or {}
            for clave in ("python", "numpy", "pandas", "scikit_learn", "threadpoolctl"):
                if versiones_estado.get(clave) != versiones.get(clave):
                    discrepancias.append(f"La versión {clave} de modelo.json no coincide con la configuración.")
            metricas_estado = estado_modelo.get("metricas_holdout") or {}
            for clave, valor in calculadas.items():
                valor_estado = metricas_estado.get(clave)
                coincide = (
                    np.allclose(np.asarray(valor_estado), np.asarray(valor), rtol=1e-10, atol=1e-12)
                    if isinstance(valor, list)
                    else isinstance(valor_estado, (int, float))
                    and np.isclose(float(valor_estado), float(valor), rtol=1e-10, atol=1e-12)
                )
                if not coincide:
                    discrepancias.append(f"La métrica {clave} de modelo.json no coincide con el recálculo holdout.")
            ajuste_discrepancias = _validar_ajuste_train(sesion.modelo, sesion.x_entrenamiento, estado_modelo)
            discrepancias.extend(ajuste_discrepancias)
        except (OSError, ValueError, TypeError, SyntaxError) as error:
            discrepancias.append(
                f"No se pudo validar modelo.json como estado de datos: {type(error).__name__}: {str(error)[:180]}"
            )
        metadata_codigo: dict[str, Any] = {}
        coincidencias_codigo = False
        ruta_codigo = sesion.directorio_experimento / "reproducir.py"
        try:
            metadata_codigo = _leer_metadatos_reproduccion(ruta_codigo)
            candidatos_esperados = [
                {
                    "nombre": item.get("modelo"),
                    "clase": item.get("clase_estimador"),
                    "parametros": item.get("parametros"),
                }
                for item in experimentos
            ]
            columnas_excluidas = sorted(
                set(preparacion.get("columnas_fuga_excluidas_en_train", []))
                | set(preparacion.get("columnas_constantes_excluidas", []))
                | set(preparacion.get("columnas_identificadoras_excluidas", []))
            )
            coincidencias_codigo = (
                metadata_codigo.get("dataset_sha256") == sesion.reporte.get("identificador_dataset_sha256")
                and metadata_codigo.get("columna_objetivo") == objetivo.get("columna_objetivo")
                and metadata_codigo.get("tipo_problema") == tipo
                and metadata_codigo.get("semilla") == configuracion.get("semilla")
                and metadata_codigo.get("limite_hilos_numericos") == 1
                and _normalizar_json(metadata_codigo.get("particion"))
                == _normalizar_json(configuracion.get("particion"))
                and metadata_codigo.get("columnas_excluidas") == columnas_excluidas
                and metadata_codigo.get("predictores_numericos") == preparacion.get("predictores_numericos", [])
                and metadata_codigo.get("predictores_categoricos") == preparacion.get("predictores_categoricos", [])
                and _normalizar_json(metadata_codigo.get("candidatos")) == _normalizar_json(candidatos_esperados)
            )
            if not coincidencias_codigo:
                discrepancias.append(
                    "Los metadatos literales de reproducir.py no coinciden con configuración y candidatos."
                )
        except (OSError, ValueError, SyntaxError, TypeError) as error:
            discrepancias.append(f"No se pudieron leer metadatos estáticos del reproducidor: {type(error).__name__}.")
        evidencias = [
            Evidencia(
                fuente="recalculo independiente sobre holdout",
                extracto=f"filas={len(y_real)}; métricas_recalculadas={calculadas}",
            ),
            Evidencia(
                fuente="validación cruzada repetida por evaluador independiente",
                extracto=json.dumps(cv_independiente, ensure_ascii=False, sort_keys=True)[:1200],
            ),
        ]
        hallazgos: list[Hallazgo] = []
        if discrepancias:
            hallazgos.append(
                Hallazgo(
                    codigo="EVAL_DISCREPANCIA_INDEPENDIENTE",
                    severidad="critica",
                    titulo="La evaluación independiente detectó discrepancias",
                    detalle="; ".join(discrepancias)[:2000],
                    evidencias=evidencias,
                )
            )
        auditoria = {
            "agente": "evaluador_modelos",
            "estado": "rechazado" if discrepancias else "aprobado",
            "metricas_recalculadas": calculadas,
            "metricas_registradas": {clave: informadas.get(clave) for clave in calculadas},
            "hallazgos": [hallazgo.model_dump(mode="json") for hallazgo in hallazgos],
            "evidencia_separacion": sesion.reporte.get("preprocesamiento", {}).get("separacion"),
            "integridad_artefactos": integridad_artefactos,
            "evaluacion_seleccion_cv": cv_independiente,
            "validacion_ajuste_train": not ajuste_discrepancias,
            "metadatos_reproduccion_coinciden": coincidencias_codigo,
            "limitaciones_auditoria": [
                "modelo.joblib no se deserializa para evitar ejecutar pickle; se verifica su hash y se contrasta "
                "el estado data-only con el pipeline en memoria."
            ],
            "disjuncion_indices_train_holdout": not bool(
                set(sesion.x_entrenamiento.index) & set(sesion.x_prueba.index)
            ),
        }
        contexto.guardar_auditoria("evaluador_modelos", auditoria)
        resultado = ResultadoAgente(
            agente="evaluador_modelos",
            estado=EstadoResultado.ERROR if discrepancias else EstadoResultado.COMPLETADO,
            resumen=(
                "La evaluación independiente encontró diferencias y no aprobó el resultado."
                if discrepancias
                else "CV, holdout, pipeline, configuración y metadatos del reproducidor coinciden independientemente."
            ),
            evidencias=evidencias,
            hallazgos=hallazgos,
            metricas={
                "filas_recalculadas": len(y_real),
                "metricas_coincidentes": not discrepancias,
                "artefactos_integros": all(integridad_artefactos.values()),
            },
        )
        return resultado.model_dump(mode="json")

    return ejecutar
