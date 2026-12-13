"""Laboratorio tabular supervisado con evaluación, auditoría y exportación segura."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import threading
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import joblib
import numpy as np
import pandas as pd
import sklearn
import threadpoolctl
from scipy import sparse
from sklearn.compose import ColumnTransformer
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
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from threadpoolctl import threadpool_limits

from ...configuracion import Configuracion
from ...datos import leer_csv_seguro
from ...modelos import EstadoResultado, Evidencia, Hallazgo, ResultadoAgente
from ...seguridad import redactar
from ..adversarial_agent import (
    auditar_datos,
    evaluar_generalizacion,
    evaluar_robustez_controlada,
    evaluar_sensibilidad_extremos,
)
from ..bug_hunter import auditar_dataframe
from .analisis_csv import TipoProblema, es_posible_identificador, perfilar_csv, recomendar_problema

if TYPE_CHECKING:
    from ...llm.adaptador import ProveedorChat
from .exportacion_csv import crear_codigo_reproducible, versiones_reproduccion

MAX_FILAS_MODELO = 20_000
MAX_CATEGORIAS = 30
MAX_CLASES = 100
MAX_BYTES_MODELO_JSON = 20_000_000


@dataclass(slots=True)
class SesionLaboratorioCSV:
    """Contexto efímero de una ejecución; no se envía al LLM ni se persiste como objeto."""

    ruta_csv: str
    datos: pd.DataFrame
    columna_objetivo: str | None
    columna_grupo: str | None
    directorio_experimento: Path
    reporte: dict[str, Any]
    modelo: Pipeline | None = None
    x_entrenamiento: pd.DataFrame | None = None
    y_entrenamiento: pd.Series | None = None
    x_prueba: pd.DataFrame | None = None
    y_prueba: pd.Series | None = None
    codigo_reproducible: str | None = None
    semilla: int = 42


class ContextoLaboratorioCSV:
    """Comparte referencias efímeras solo entre herramientas autorizadas del mismo experimento."""

    def __init__(self) -> None:
        self.sesion: SesionLaboratorioCSV | None = None
        self.decision_objetivo: dict[str, Any] | None = None
        self._ruta_decision: str | None = None
        self._bloqueo = threading.RLock()
        self.proveedor_llm: ProveedorChat | None = None

    def registrar_decision_objetivo(self, ruta_csv: str, decision: dict[str, Any]) -> None:
        """Conserva la interpretación tipada para las etapas dependientes del mismo flujo."""
        with self._bloqueo:
            self._ruta_decision = ruta_csv
            self.decision_objetivo = dict(decision)

    def obtener_decision_objetivo(self, ruta_csv: str) -> dict[str, Any] | None:
        """Devuelve la decisión solo para la ruta que recibió aprobación del flujo."""
        with self._bloqueo:
            if self._ruta_decision is None and self.decision_objetivo is None:
                return None
            if ruta_csv != self._ruta_decision:
                raise PermissionError("La decisión no corresponde al CSV autorizado en esta ejecución.")
            return dict(self.decision_objetivo) if self.decision_objetivo is not None else None

    def registrar_codigo_reproducible(self, codigo: str) -> None:
        """Guarda el código estático generado por plantilla para revisión independiente."""
        with self._bloqueo:
            if self.sesion is None:
                raise ValueError("El código reproducible solo se asocia a un laboratorio activo.")
            self.sesion.codigo_reproducible = codigo

    def inicializar(
        self,
        *,
        ruta_csv: str,
        datos: pd.DataFrame,
        columna_objetivo: str | None,
        columna_grupo: str | None,
        directorio_experimento: Path,
        reporte: dict[str, Any],
    ) -> None:
        self.sesion = SesionLaboratorioCSV(
            ruta_csv=ruta_csv,
            datos=datos,
            columna_objetivo=columna_objetivo,
            columna_grupo=columna_grupo,
            directorio_experimento=directorio_experimento,
            reporte=reporte,
        )

    def requerir_sesion(
        self,
        ruta_csv: str,
        columna_objetivo: str | None,
        columna_grupo: str | None,
    ) -> SesionLaboratorioCSV:
        sesion = self.sesion
        if sesion is None or sesion.ruta_csv != ruta_csv:
            raise ValueError("No existe un laboratorio CSV activo para esa entrada.")
        if (columna_objetivo is not None and sesion.columna_objetivo != columna_objetivo) or (
            columna_grupo is not None and sesion.columna_grupo != columna_grupo
        ):
            raise PermissionError("La auditoría no puede cambiar el objetivo o el grupo confirmados.")
        return sesion

    def guardar_auditoria(self, nombre: str, contenido: dict[str, Any]) -> None:
        with self._bloqueo:
            if self.sesion is None:
                raise ValueError("No existe una sesión de laboratorio CSV que actualizar.")
            auditorias = self.sesion.reporte.setdefault("auditorias", {})
            auditorias[nombre] = contenido
            requeridas = set(self.sesion.reporte.get("auditorias_requeridas", ["bug_hunter", "adversarial_agent"]))
            if requeridas.issubset(auditorias):
                if self.sesion.reporte.get("estado") == "pendiente_auditorias":
                    self.sesion.reporte["estado"] = "completado"
                self.sesion.reporte.pop("auditorias_pendientes", None)
            pendientes = sorted(requeridas.difference(auditorias))
            if pendientes:
                self.sesion.reporte["auditorias_pendientes"] = pendientes
            else:
                self.sesion.reporte.pop("auditorias_pendientes", None)
            _guardar_informe(self.sesion.directorio_experimento, self.sesion.reporte)


def _json_seguro(valor: Any) -> Any:
    """Convierte estados numéricos a JSON y evita NaN e infinitos."""
    if isinstance(valor, dict):
        return {str(clave): _json_seguro(dato) for clave, dato in valor.items()}
    if isinstance(valor, (list, tuple)):
        return [_json_seguro(dato) for dato in valor]
    if sparse.issparse(valor):
        matriz = valor.tocsr()
        return {
            "formato": "matriz_csr_v1",
            "forma": list(matriz.shape),
            "datos": _json_seguro(matriz.data),
            "indices": _json_seguro(matriz.indices),
            "indptr": _json_seguro(matriz.indptr),
        }
    if isinstance(valor, np.ndarray):
        if valor.dtype.names:
            return [{nombre: _json_seguro(registro[nombre]) for nombre in valor.dtype.names} for registro in valor]
        return _json_seguro(valor.tolist())
    if isinstance(valor, np.generic):
        return _json_seguro(valor.item())
    if valor is None or isinstance(valor, (str, bool)):
        return valor
    if isinstance(valor, int):
        return int(valor)
    if isinstance(valor, float):
        return float(valor) if np.isfinite(valor) else None
    return str(valor)


def _escribir_privado(ruta: Path, contenido: str, *, reemplazar: bool = False) -> None:
    banderas = os.O_WRONLY | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    banderas |= os.O_TRUNC if reemplazar else os.O_EXCL
    descriptor = os.open(
        ruta,
        banderas,
        0o600,
    )
    with os.fdopen(descriptor, "w", encoding="utf-8") as archivo:
        archivo.write(contenido)
        archivo.write("\n")


def _columnas_fuga(datos: pd.DataFrame, objetivo: str, excluidas: set[str]) -> list[str]:
    y = datos[objetivo].reset_index(drop=True)
    resultado: list[str] = []
    for columna in datos.columns:
        if columna == objetivo or columna in excluidas:
            continue
        serie = datos[columna].reset_index(drop=True)
        iguales = serie.equals(y)
        correlacion = None
        if pd.api.types.is_numeric_dtype(serie) and pd.api.types.is_numeric_dtype(y):
            valor = pd.concat([serie, y], axis=1).corr().iloc[0, 1]
            if np.isfinite(valor):
                correlacion = float(valor)
        if iguales or (correlacion is not None and abs(correlacion) >= 0.9999):
            resultado.append(str(columna))
    return resultado


def _preparar_variables(
    datos: pd.DataFrame,
    objetivo: str,
    columna_grupo: str | None,
) -> tuple[pd.DataFrame, pd.Series, list[str], list[str], int, int]:
    """Crea una copia de trabajo sin aprender estadísticas de predictores."""
    copia = datos.copy(deep=True)
    duplicados = int(copia.duplicated().sum())
    if duplicados:
        copia = copia.drop_duplicates(keep="first").copy()
    sin_objetivo = int(copia[objetivo].isna().sum())
    copia = copia.loc[copia[objetivo].notna()].copy()
    y = copia[objetivo].copy()
    utilizables = [str(nombre) for nombre in copia.columns if nombre not in {objetivo, columna_grupo}]
    if not utilizables:
        raise ValueError("El CSV no contiene predictores aparte del objetivo y la columna de grupo.")
    x = copia[utilizables].copy()
    numericas = [nombre for nombre in utilizables if pd.api.types.is_numeric_dtype(x[nombre])]
    categoricas = [nombre for nombre in utilizables if nombre not in numericas]
    for nombre in numericas:
        x[nombre] = pd.to_numeric(x[nombre], errors="coerce").replace([np.inf, -np.inf], np.nan)
    for nombre in categoricas:
        normalizada = x[nombre].astype("string")
        x[nombre] = normalizada.astype(object).where(normalizada.notna(), np.nan)
    no_finitas_objetivo = 0
    if pd.api.types.is_numeric_dtype(y):
        numerico = pd.to_numeric(y, errors="coerce")
        finitas = np.isfinite(numerico.to_numpy(dtype=float, na_value=np.nan))
        no_finitas_objetivo = int((~finitas).sum())
        x = x.loc[finitas].copy()
        y = numerico.loc[finitas].copy()
    return (
        x.reset_index(drop=True),
        y.reset_index(drop=True),
        numericas,
        categoricas,
        duplicados,
        sin_objetivo + no_finitas_objetivo,
    )


def _detectar_dependencia_particion(
    datos: pd.DataFrame,
    objetivo: str,
    columna_grupo: str | None,
    columna_tiempo: str | None,
) -> list[str]:
    """Detecta casos donde una partición aleatoria podría inflar la evaluación."""
    for declarada in (columna_grupo, columna_tiempo):
        if declarada is not None and declarada not in datos.columns:
            raise ValueError(f"La columna de partición declarada {declarada!r} no existe en el CSV.")
        if declarada == objetivo:
            raise ValueError("La columna objetivo no puede actuar como grupo ni como índice temporal.")
    if columna_grupo is not None and columna_tiempo is not None:
        return [
            "Se declararon simultáneamente grupos y tiempo; esta versión no implementa una partición combinada segura."
        ]
    motivos: list[str] = []
    if columna_tiempo is not None:
        motivos.append(f"Se declaró la columna temporal {columna_tiempo!r}.")
    tokens_tiempo = {"date", "fecha", "time", "timestamp", "datetime", "instante"}
    tokens_grupo = {
        "account", "cliente", "customer", "device", "dispositivo", "grupo", "group", "household",
        "paciente", "patient", "session", "sesion", "subject", "sujeto", "user", "usuario",
    }
    for columna in datos.columns:
        nombre = str(columna)
        if nombre == objetivo:
            continue
        normalizado = nombre.casefold().replace("-", "_").replace(" ", "_")
        partes = set(normalizado.split("_"))
        if nombre == columna_tiempo or pd.api.types.is_datetime64_any_dtype(datos[nombre]):
            motivos.append(f"La columna {nombre!r} parece temporal; una partición aleatoria no conserva cronología.")
        elif partes.intersection(tokens_tiempo):
            motivos.append(f"El nombre de la columna {nombre!r} sugiere tiempo; confirme --columna-tiempo.")
        es_grupo_de_entidad = partes.intersection(tokens_grupo) and datos[nombre].nunique(dropna=True) < len(datos)
        if nombre == columna_grupo and es_grupo_de_entidad:
            motivos.append(f"La columna de grupo declarada {nombre!r} contiene entidades repetidas.")
        elif nombre != columna_grupo and es_grupo_de_entidad:
            motivos.append(f"La columna {nombre!r} contiene grupos repetidos; confirme --columna-grupo.")
    return list(dict.fromkeys(motivos))


def _crear_pipeline(estimador: Any, numericas: list[str], categoricas: list[str]) -> Pipeline:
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
                        ("codificador", OneHotEncoder(handle_unknown="ignore", max_categories=MAX_CATEGORIAS)),
                    ]
                ),
                categoricas,
            )
        )
    preprocesador = ColumnTransformer(transformadores, remainder="drop", sparse_threshold=0.3)
    return Pipeline([("preprocesamiento", preprocesador), ("estimador", estimador)])


def _candidatos(
    tipo: TipoProblema,
    filas: int,
    dimensiones_aprox: int,
    presupuesto: int,
    semilla: int,
) -> list[tuple[str, Any]]:
    if tipo == TipoProblema.REGRESION:
        candidatos: list[tuple[str, Any]] = [
            ("Regresión lineal", LinearRegression()),
            ("Árbol de decisión", DecisionTreeRegressor(max_depth=8, random_state=semilla)),
            ("Random Forest", RandomForestRegressor(n_estimators=80, max_depth=10, n_jobs=1, random_state=semilla)),
        ]
        if filas <= 5_000 and dimensiones_aprox <= 256:
            candidatos.extend(
                [
                    ("KNN", KNeighborsRegressor(n_neighbors=3, weights="distance", n_jobs=1)),
                    (
                        "Gradient Boosting",
                        GradientBoostingRegressor(n_estimators=60, max_depth=2, random_state=semilla),
                    ),
                ]
            )
        else:
            candidatos.append(
                ("Gradient Boosting", GradientBoostingRegressor(n_estimators=30, max_depth=1, random_state=semilla))
            )
        if filas <= 2_000 and dimensiones_aprox <= 128:
            candidatos.append(("MLP", MLPRegressor(hidden_layer_sizes=(32,), max_iter=250, random_state=semilla)))
        candidatos.extend(
            [
                ("Ridge alpha=1", Ridge(alpha=1.0)),
                ("Lasso alpha=0.05", Lasso(alpha=0.05, max_iter=3000, random_state=semilla)),
                (
                    "Extra Trees",
                    ExtraTreesRegressor(n_estimators=80, max_depth=10, n_jobs=1, random_state=semilla),
                ),
                ("Ridge alpha=10", Ridge(alpha=10.0)),
                ("Lasso alpha=0.01", Lasso(alpha=0.01, max_iter=3000, random_state=semilla)),
            ]
        )
    else:
        candidatos = [
            ("Regresión logística", LogisticRegression(max_iter=500, class_weight="balanced", random_state=semilla)),
            (
                "Árbol de decisión",
                DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=semilla),
            ),
            (
                "Random Forest",
                RandomForestClassifier(
                    n_estimators=80, max_depth=10, n_jobs=1, class_weight="balanced", random_state=semilla
                ),
            ),
        ]
        if filas <= 5_000 and dimensiones_aprox <= 256:
            candidatos.extend(
                [
                    ("KNN", KNeighborsClassifier(n_neighbors=3, weights="distance", n_jobs=1)),
                    (
                        "Gradient Boosting",
                        GradientBoostingClassifier(n_estimators=60, max_depth=2, random_state=semilla),
                    ),
                ]
            )
        else:
            candidatos.append(
                ("Gradient Boosting", GradientBoostingClassifier(n_estimators=30, max_depth=1, random_state=semilla))
            )
        if filas <= 2_000 and dimensiones_aprox <= 128:
            candidatos.append(("MLP", MLPClassifier(hidden_layer_sizes=(32,), max_iter=250, random_state=semilla)))
        candidatos.extend(
            [
                (
                    "Extra Trees",
                    ExtraTreesClassifier(
                        n_estimators=80, max_depth=10, n_jobs=1, class_weight="balanced", random_state=semilla
                    ),
                ),
                (
                    "Árbol profundidad=4",
                    DecisionTreeClassifier(max_depth=4, class_weight="balanced", random_state=semilla),
                ),
                (
                    "Random Forest 140 árboles",
                    RandomForestClassifier(
                        n_estimators=140, max_depth=10, n_jobs=1, class_weight="balanced", random_state=semilla
                    ),
                ),
            ]
        )
    return candidatos[:presupuesto]


def _evaluar_holdout(modelo: Pipeline, x: pd.DataFrame, y: pd.Series, tipo: TipoProblema) -> dict[str, Any]:
    predicciones = modelo.predict(x)
    if tipo == TipoProblema.REGRESION:
        real = y.astype(float)
        estimado = np.asarray(predicciones, dtype=float)
        mse = float(mean_squared_error(real, estimado))
        return {
            "mae": float(mean_absolute_error(real, estimado)),
            "mse": mse,
            "rmse": float(np.sqrt(mse)),
            "r2": float(r2_score(real, estimado)),
            "filas_prueba": int(len(y)),
        }
    esperado = y.to_numpy()
    estimado = np.asarray(predicciones)
    metricas: dict[str, Any] = {
        "accuracy": float(accuracy_score(esperado, estimado)),
        "precision_macro": float(precision_score(esperado, estimado, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(esperado, estimado, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(esperado, estimado, average="macro", zero_division=0)),
        "matriz_confusion": confusion_matrix(esperado, estimado).tolist(),
        "filas_prueba": int(len(y)),
    }
    estimador = modelo.named_steps["estimador"]
    if hasattr(estimador, "predict_proba"):
        probabilidades = np.asarray(modelo.predict_proba(x), dtype=float)
        clases = np.asarray(estimador.classes_)
        areas_precision_recall: list[float] = []
        for indice, clase in enumerate(clases):
            binario = esperado == clase
            if not np.any(binario) or np.all(binario):
                continue
            precision, recall, _ = precision_recall_curve(binario, probabilidades[:, indice])
            areas_precision_recall.append(float(auc(recall[::-1], precision[::-1])))
        if len(areas_precision_recall) == len(clases):
            metricas["pr_auc_macro"] = float(np.mean(areas_precision_recall))
        try:
            if len(clases) == 2:
                metricas["roc_auc"] = float(roc_auc_score(esperado, probabilidades[:, 1]))
            elif len(np.unique(esperado)) == len(clases):
                metricas["roc_auc_ovr_macro"] = float(
                    roc_auc_score(esperado, probabilidades, multi_class="ovr", average="macro", labels=clases)
                )
        except ValueError:
            pass
    return metricas


def _estado_arbol(arbol: Any) -> dict[str, Any]:
    estructura = arbol.tree_
    return {
        "n_nodos": int(estructura.node_count),
        "n_caracteristicas": int(estructura.n_features),
        "hijos_izquierdos": _json_seguro(estructura.children_left),
        "hijos_derechos": _json_seguro(estructura.children_right),
        "caracteristicas": _json_seguro(estructura.feature),
        "umbrales": _json_seguro(estructura.threshold),
        "valores": _json_seguro(estructura.value),
        "muestras_nodo": _json_seguro(estructura.n_node_samples),
        "impureza": _json_seguro(estructura.impurity),
    }


def _estado_estimador(estimador: Any) -> dict[str, Any]:
    """Exporta atributos de las clases sklearn permitidas; nunca serializa objetos ejecutables."""
    nombre = type(estimador).__name__
    estado: dict[str, Any] = {"clase": nombre, "parametros": _json_seguro(estimador.get_params(deep=False))}
    if isinstance(estimador, (LogisticRegression, LinearRegression, Ridge, Lasso)):
        estado.update(
            {
                "coeficientes": _json_seguro(estimador.coef_),
                "intercepto": _json_seguro(estimador.intercept_),
                "clases": _json_seguro(getattr(estimador, "classes_", [])),
            }
        )
    elif isinstance(estimador, (DecisionTreeClassifier, DecisionTreeRegressor)):
        estado["arbol"] = _estado_arbol(estimador)
        estado["clases"] = _json_seguro(getattr(estimador, "classes_", []))
    elif isinstance(
        estimador,
        (RandomForestClassifier, RandomForestRegressor, ExtraTreesClassifier, ExtraTreesRegressor),
    ):
        estado["arboles"] = [_estado_arbol(arbol) for arbol in estimador.estimators_]
        estado["clases"] = _json_seguro(getattr(estimador, "classes_", []))
    elif isinstance(estimador, (GradientBoostingClassifier, GradientBoostingRegressor)):
        estado["etapas"] = [[_estado_arbol(arbol) for arbol in fila] for fila in estimador.estimators_]
        estado["tasa_aprendizaje"] = float(estimador.learning_rate)
        estado["inicializador"] = {
            "clase": type(estimador.init_).__name__,
            "prior": _json_seguro(getattr(estimador.init_, "class_prior_", None)),
            "constante": _json_seguro(getattr(estimador.init_, "constant_", None)),
        }
        estado["clases"] = _json_seguro(getattr(estimador, "classes_", []))
    elif isinstance(estimador, (KNeighborsClassifier, KNeighborsRegressor)):
        estado["muestras_ajuste"] = _json_seguro(estimador._fit_X)
        estado["etiquetas_ajuste"] = _json_seguro(estimador._y)
        estado["clases"] = _json_seguro(getattr(estimador, "classes_", []))
    elif isinstance(estimador, (MLPClassifier, MLPRegressor)):
        estado.update(
            {
                "pesos": _json_seguro(estimador.coefs_),
                "sesgos": _json_seguro(estimador.intercepts_),
                "activacion": estimador.activation,
                "activacion_salida": estimador.out_activation_,
                "clases": _json_seguro(getattr(estimador, "classes_", [])),
            }
        )
    else:
        raise TypeError(f"No está permitido exportar el estado de {nombre}.")
    return estado


def _estado_preprocesamiento(modelo: Pipeline) -> dict[str, Any]:
    preprocesador: ColumnTransformer = modelo.named_steps["preprocesamiento"]
    transformadores: list[dict[str, Any]] = []
    for nombre, tuberia, columnas in preprocesador.transformers_:
        if nombre == "remainder" or isinstance(tuberia, str):
            continue
        pasos = dict(tuberia.named_steps)
        detalle: dict[str, Any] = {"nombre": nombre, "columnas": list(columnas)}
        imputador = pasos.get("imputador")
        if imputador is not None:
            detalle["valores_imputacion"] = _json_seguro(imputador.statistics_)
        escalador = pasos.get("escalador")
        if escalador is not None:
            if hasattr(escalador, "mean_"):
                detalle["media_escalado"] = _json_seguro(escalador.mean_)
            if hasattr(escalador, "data_min_"):
                detalle["minimos_ajuste"] = _json_seguro(escalador.data_min_)
                detalle["maximos_ajuste"] = _json_seguro(escalador.data_max_)
            detalle["escala"] = _json_seguro(escalador.scale_)
        codificador = pasos.get("codificador")
        if codificador is not None:
            detalle["categorias"] = _json_seguro(codificador.categories_)
            detalle["categorias_infrecuentes"] = _json_seguro(codificador.infrequent_categories_)
        transformadores.append(detalle)
    return {"transformadores": transformadores}


def _hallazgo_robustez(resultado: dict[str, Any]) -> list[Hallazgo]:
    caida = float(resultado["caida_score"])
    if not np.isfinite(caida):
        raise ValueError("La caída adversarial de score no es finita.")
    if caida < 0.1:
        return []
    metrica = str(resultado.get("metrica_score", "score"))
    unidad = (
        "puntos absolutos de R² (métrica sin límite inferior)"
        if metrica == "r2"
        else "puntos de F1 macro (escala 0–1)"
    )
    return [
        Hallazgo(
            codigo="ADV_SENSIBILIDAD_PERTURBACION",
            severidad="media" if caida < 0.25 else "alta",
            titulo="El rendimiento cambia ante perturbación numérica controlada",
            detalle=(
                f"La métrica {metrica} cayó {caida:.4f} {unidad} tras añadir ruido gaussiano con sigma de 0.05 "
                "desviaciones estándar calculadas en train. Los límites 0.10 (informativo) y 0.25 (alto) son "
                "heurísticos, no pruebas de significancia; R² puede ser negativo. Esta prueba acotada no cubre "
                "ataques adaptativos."
            ),
            evidencias=[
                Evidencia(
                    fuente="evaluación adversarial controlada",
                    extracto=(
                        f"métrica={metrica}; tipo={resultado.get('tipo_perturbacion')}; "
                        f"score_base={resultado['score_base']:.4f}; "
                        f"score_perturbado={resultado['score_perturbado']:.4f}; "
                        f"caida_absoluta={caida:.4f}; observaciones={resultado['observaciones']}; "
                        f"umbral_medio=0.10; umbral_alto=0.25; columnas={resultado.get('columnas_perturbadas', [])}"
                    ),
                )
            ],
        )
    ]


def _hallazgo_extremos(resultado: dict[str, Any]) -> list[Hallazgo]:
    caida = float(resultado["caida_score"])
    if not np.isfinite(caida):
        raise ValueError("La caída ante valores extremos no es finita.")
    if caida < 0.1:
        return []
    metrica = str(resultado.get("metrica_score", "score"))
    unidad = (
        "puntos absolutos de R² (métrica sin límite inferior)"
        if metrica == "r2"
        else "puntos de F1 macro (escala 0–1)"
    )
    return [
        Hallazgo(
            codigo="ADV_SENSIBILIDAD_VALORES_EXTREMOS",
            severidad="media" if caida < 0.25 else "alta",
            titulo="El rendimiento cambia ante valores extremos controlados",
            detalle=(
                f"La métrica {metrica} cayó {caida:.4f} {unidad} al alterar individualmente hasta el 5% de filas "
                f"del holdout; el peor caso fue {resultado.get('columna_peor_caso')!r} "
                f"({resultado.get('direccion_peor_caso')}). Se probaron extremos ±10 IQR, con mediana e IQR de train. "
                "Los límites 0.10 (informativo) y 0.25 (alto) son "
                "heurísticos, no pruebas de significancia; R² puede ser negativo."
            ),
            evidencias=[
                Evidencia(
                    fuente="prueba adversarial de valores extremos",
                    extracto=(
                        f"métrica={metrica}; tipo={resultado.get('tipo_perturbacion')}; "
                        f"score_base={resultado['score_base']:.4f}; "
                        f"score_extremos={resultado['score_extremos']:.4f}; caida_absoluta={caida:.4f}; "
                        f"columnas={resultado['resultados_por_columna']}; umbral_medio=0.10; umbral_alto=0.25"
                    ),
                )
            ],
        )
    ]


def _texto_markdown(valor: Any) -> str:
    """Evita que nombres o textos importados del CSV alteren la estructura Markdown."""
    texto = str(valor).replace("\r", " ").replace("\n", " ").replace("|", "\\|")
    return texto.replace(chr(96), "\\" + chr(96))


def _lista_markdown(datos: dict[str, Any], clave: str, vacio: str) -> str:
    valores = datos.get(clave, [])
    return _texto_markdown(", ".join(map(str, valores)) or vacio)


def _linea_lista_markdown(titulo: str, datos: dict[str, Any], clave: str, vacio: str) -> str:
    return f"{titulo}: {_lista_markdown(datos, clave, vacio)}."


def _generar_informe_markdown(reporte: dict[str, Any]) -> str:
    """Renderiza un informe legible usando únicamente mediciones ya registradas."""
    conjunto = reporte.get("conjunto_datos") or {}
    objetivo = reporte.get("objetivo") or {}
    preprocesamiento = reporte.get("preprocesamiento") or {}
    configuracion = reporte.get("configuracion_experimento") or {}
    lineas = [
        "# Informe del laboratorio CSV",
        "",
        f"**Estado:** {_texto_markdown(reporte.get('estado', 'desconocido'))}",
        "",
        "## Dataset",
        "",
        (
            f"Filas: {conjunto.get('filas', 0)}; columnas: {conjunto.get('columnas', 0)}; "
            f"filas duplicadas: {conjunto.get('duplicados', 0)}."
        ),
        f"Identificador SHA-256: {_texto_markdown(reporte.get('identificador_dataset_sha256', 'no calculado'))}",
        "",
        "## Perfil de columnas",
        "",
        "| Columna | Tipo | Distintos | Ausentes | Cardinalidad | Posible ID | Anomalías IQR |",
        "| --- | --- | ---: | ---: | ---: | --- | ---: |",
    ]
    for perfil in conjunto.get("perfil_columnas", []):
        lineas.append(
            "| "
            + " | ".join(
                [
                    _texto_markdown(perfil.get("nombre", "")),
                    _texto_markdown(perfil.get("tipo_detectado", "")),
                    str(perfil.get("valores_distintos", 0)),
                    str(perfil.get("valores_ausentes", 0)),
                    f"{float(perfil.get('cardinalidad', 0.0)):.3f}",
                    "sí" if perfil.get("posible_identificador") else "no",
                    str(perfil.get("anomalías_iqr", 0)),
                ]
            )
            + " |"
        )
    lineas.extend(["", "## Objetivo y problema", ""])
    columna_objetivo = objetivo.get("columna_objetivo")
    lineas.append(f"Columna objetivo: {_texto_markdown(columna_objetivo or 'sin seleccionar')}.")
    lineas.append(f"Tipo sugerido: {_texto_markdown(objetivo.get('tipo_sugerido') or 'sin sugerencia')}.")
    lineas.append(f"Tipo confirmado: {_texto_markdown(objetivo.get('tipo_confirmado') or 'pendiente')}.")
    for motivo in objetivo.get("motivos", []):
        lineas.append(f"- {_texto_markdown(motivo)}")
    decision = reporte.get("decision_supervisor")
    if decision:
        lineas.extend(["", "### Decisión del supervisor", ""])
        etiqueta_confianza = (
            "confianza autoinformada de Nemotron (no calibrada)"
            if decision.get("tipo_confianza") == "autoinformada_llm"
            else "confianza léxica local"
        )
        lineas.append(
            f"{etiqueta_confianza}: {float(decision.get('confianza_lexica', 0.0)):.3f}; "
            f"candidatos revisados: {_texto_markdown(decision.get('candidatos', []))}."
        )
        for motivo in decision.get("motivos", []):
            lineas.append(f"- {_texto_markdown(motivo)}")
    lineas.extend(["", "## Preprocesamiento", ""])
    if preprocesamiento:
        lineas.extend(
            [
                f"Filas utilizables: {preprocesamiento.get('filas_utilizables', 0)}.",
                f"Filas inválidas excluidas: {preprocesamiento.get('filas_invalidas_excluidas', 0)}.",
                f"Predictores numéricos: {_lista_markdown(preprocesamiento, 'predictores_numericos', 'ninguno')}.",
                f"Predictores categóricos: {_lista_markdown(preprocesamiento, 'predictores_categoricos', 'ninguno')}.",
                _linea_lista_markdown(
                    "Columnas constantes excluidas", preprocesamiento, "columnas_constantes_excluidas", "ninguna"
                ),
                _linea_lista_markdown(
                    "Identificadores excluidos", preprocesamiento, "columnas_identificadoras_excluidas", "ninguno"
                ),
                _linea_lista_markdown(
                    "Fuga detectada en train", preprocesamiento, "columnas_fuga_excluidas_en_train", "ninguna"
                ),
                _texto_markdown(preprocesamiento.get("separacion", "")),
            ]
        )
    else:
        lineas.append("No hubo entrenamiento; se guardó el perfil y la razón correspondiente.")
    lineas.extend(["", "## Algoritmos probados", ""])
    experimentos = reporte.get("experimentos", [])
    if experimentos:
        lineas.extend(["| Modelo | Estado | Criterio CV | Media | Desviación |", "| --- | --- | --- | ---: | ---: |"])
        for experimento in experimentos:
            cv = experimento.get("metricas_cv") or {}
            media = cv.get("media")
            desviacion = cv.get("desviacion")
            lineas.append(
                "| "
                + " | ".join(
                    [
                        _texto_markdown(experimento.get("modelo", "")),
                        _texto_markdown(experimento.get("estado", "")),
                        _texto_markdown(cv.get("puntuacion", "")),
                        f"{media:.4f}" if isinstance(media, (int, float)) else "—",
                        f"{desviacion:.4f}" if isinstance(desviacion, (int, float)) else "—",
                    ]
                )
                + " |"
            )
    else:
        lineas.append("No se ejecutaron candidatos.")
    if reporte.get("grafico_comparacion"):
        lineas.append(f"\nGráfico comparativo: `{_texto_markdown(reporte['grafico_comparacion'])}`.")
    benchmark = reporte.get("benchmark_convencional")
    if benchmark:
        lineas.extend(["", "## Referencia convencional Scikit-learn", ""])
        lineas.append(
            f"Baseline: {_texto_markdown(benchmark.get('baseline'))}; "
            f"CV: {_texto_markdown(benchmark.get('metricas_cv_baseline'))}; "
            f"holdout: {_texto_markdown(benchmark.get('metricas_holdout_baseline'))}."
        )
        lineas.append(_texto_markdown(benchmark.get("comparacion", "")))
    seleccionado = reporte.get("modelo_seleccionado")
    lineas.extend(["", "## Comparación y modelo seleccionado", ""])
    if seleccionado:
        lineas.append(
            f"Modelo elegido: **{_texto_markdown(seleccionado.get('nombre', ''))}**. "
            f"Criterio: {_texto_markdown(seleccionado.get('criterio', ''))}."
        )
    else:
        lineas.append("No se seleccionó ningún modelo.")
    metricas = reporte.get("metricas_holdout") or {}
    lineas.extend(["", "## Métricas de holdout", ""])
    metricas_visibles = {clave: valor for clave, valor in metricas.items() if clave != "generalizacion"}
    if metricas_visibles:
        lineas.extend(["| Métrica | Valor |", "| --- | ---: |"])
        for nombre, valor in metricas_visibles.items():
            texto_valor = (
                json.dumps(valor, ensure_ascii=False)
                if isinstance(valor, (list, dict))
                else f"{valor:.4f}"
                if isinstance(valor, float)
                else str(valor)
            )
            lineas.append(f"| {_texto_markdown(nombre)} | {_texto_markdown(texto_valor)} |")
        if metricas.get("generalizacion"):
            generalizacion = metricas["generalizacion"]
            lineas.append(f"\nBrecha train/test de score: {_texto_markdown(generalizacion.get('brecha_score'))}.")
    else:
        lineas.append("No hay métricas de evaluación porque no se entrenó un modelo.")
    avisos = reporte.get("advertencias_ajuste_final", [])
    if avisos:
        lineas.extend(["", "## Advertencias de ajuste", ""])
        for aviso in avisos:
            lineas.append(
                f"- {_texto_markdown(aviso.get('tipo'))}: {_texto_markdown(aviso.get('detalle'))}"
            )
    lineas.extend(["", "## Auditorías independientes", ""])
    auditorias = reporte.get("auditorias") or {}
    if not auditorias:
        lineas.append("Las auditorías están pendientes.")
    for nombre, auditoria in auditorias.items():
        hallazgos = auditoria.get("hallazgos", [])
        lineas.extend(["### " + _texto_markdown(nombre), "", f"Hallazgos: {len(hallazgos)}.", ""])
        if hallazgos:
            lineas.extend(["| Código | Severidad | Hallazgo | Evidencia |", "| --- | --- | --- | --- |"])
            for hallazgo in hallazgos:
                evidencias = hallazgo.get("evidencias", [])
                evidencia = evidencias[0].get("extracto", "") if evidencias else "Sin evidencia adjunta."
                lineas.append(
                    "| "
                    + " | ".join(
                        [
                            _texto_markdown(hallazgo.get("codigo", "")),
                            _texto_markdown(hallazgo.get("severidad", "")),
                            _texto_markdown(hallazgo.get("titulo", "")),
                            _texto_markdown(evidencia),
                        ]
                    )
                    + " |"
                )
    lineas.extend(["", "## Limitaciones", ""])
    for limitacion in reporte.get("limitaciones", []):
        lineas.append(f"- {_texto_markdown(limitacion)}")
    lineas.extend(["", "## Conclusiones", ""])
    if seleccionado:
        experimento_ganador = next(
            (
                experimento
                for experimento in experimentos
                if experimento.get("modelo") == seleccionado.get("nombre") and experimento.get("estado") == "completado"
            ),
            None,
        )
        metricas_ganador = (experimento_ganador.get("metricas_cv") or {}) if experimento_ganador else {}
        valor_cv = metricas_ganador.get("media")
        if isinstance(valor_cv, (int, float)):
            lineas.append(
                f"Se seleccionó {_texto_markdown(seleccionado.get('nombre'))} mediante "
                f"{_texto_markdown(metricas_ganador.get('puntuacion') or 'validación cruzada')} "
                f"con media {float(valor_cv):.4f} en train."
            )
        else:
            lineas.append(
                f"Se seleccionó {_texto_markdown(seleccionado.get('nombre'))} según la comparación CV registrada."
            )
        lineas.append("El holdout se reservó para evaluación y no se usó para elegir el modelo.")
        if auditorias:
            hallazgos_total = sum(len(auditoria.get("hallazgos", [])) for auditoria in auditorias.values())
            lineas.append(f"Los auditores independientes documentaron {hallazgos_total} hallazgos.")
    else:
        lineas.append(
            "No se afirma un resultado de entrenamiento. Revise la confirmación del objetivo, el tamaño de los datos "
            "o el estado registrado para cada candidato."
        )
    exportacion = reporte.get("exportacion")
    if exportacion:
        lineas.extend(
            [
                "",
                "## Exportación",
                "",
                (
                    f"Archivo: {_texto_markdown(exportacion.get('archivo'))}; "
                    f"formato: {_texto_markdown(exportacion.get('formato'))}; "
                    f"SHA-256: {_texto_markdown(exportacion.get('sha256'))}."
                ),
                (
                    f"Modelo ajustado: {_texto_markdown((exportacion.get('modelo_entrenado') or {}).get('archivo'))}; "
                    "código de reproducción: "
                    f"{_texto_markdown((exportacion.get('codigo_reproducible') or {}).get('archivo'))}; "
                    f"dependencias: {_texto_markdown(exportacion.get('dependencias'))}."
                ),
                "El JSON es data-only. Joblib es serialización ejecutable: cargue únicamente este artefacto "
                "local generado por NEXUS.",
            ]
        )
    if reporte.get("supervision"):
        lineas.extend(
            [
                "",
                "## Supervisión y procesamiento",
                "",
                f"Motor: {_texto_markdown(reporte['supervision'].get('motor'))}.",
                _texto_markdown(reporte["supervision"].get("aviso", "")),
            ]
        )
    if reporte.get("publicacion"):
        lineas.extend(
            [
                "",
                "## Entrega",
                "",
                f"Directorio: `{_texto_markdown(reporte['publicacion'].get('directorio'))}`.",
                "Archivos publicados: " + _texto_markdown(reporte["publicacion"].get("archivos", [])) + ".",
            ]
        )
    versiones = configuracion.get("versiones") or {}
    if versiones:
        lineas.extend(
            [
                "",
                "## Configuración y versiones",
                "",
                (
                    f"Semilla: {configuracion.get('semilla')}; presupuesto de experimentos: "
                    f"{configuracion.get('presupuesto_experimentos')}; versiones: "
                    + ", ".join(
                        f"{_texto_markdown(nombre)} {_texto_markdown(version)}" for nombre, version in versiones.items()
                    )
                ),
            ]
        )
    lineas.append("")
    return "\n".join(lineas)


def _guardar_informe(directorio: Path, reporte: dict[str, Any]) -> None:
    contenido = json.dumps(_json_seguro(reporte), ensure_ascii=False, indent=2, allow_nan=False)
    _escribir_privado(directorio / "informe_csv.json", contenido, reemplazar=True)
    _escribir_privado(
        directorio / "informe_csv.md",
        _generar_informe_markdown(reporte),
        reemplazar=True,
    )


def ejecutar_laboratorio_csv(
    datos: pd.DataFrame,
    *,
    ruta_csv: Path,
    configuracion: Configuracion,
    directorio_experimento: Path,
    ruta_declarada: str,
    columna_objetivo: str | None,
    contexto: ContextoLaboratorioCSV,
    confirmar_problema: TipoProblema | None = None,
    columna_grupo: str | None = None,
    columna_tiempo: str | None = None,
    presupuesto_experimentos: int = 5,
    semilla: int = 42,
) -> ResultadoAgente:
    """Ejecuta perfilado, selección CV, holdout, auditoría y exportación JSON data-only."""
    if not 1 <= presupuesto_experimentos <= 24:
        raise ValueError("El presupuesto debe estar entre 1 y 24 experimentos.")
    decision_supervisor = contexto.obtener_decision_objetivo(ruta_declarada)
    if columna_objetivo is None and decision_supervisor is not None:
        objetivo_inferido = decision_supervisor.get("columna_objetivo")
        if isinstance(objetivo_inferido, str):
            columna_objetivo = objetivo_inferido
    elif (
        columna_objetivo is not None
        and decision_supervisor is not None
        and decision_supervisor.get("columna_objetivo") != columna_objetivo
    ):
        raise PermissionError("La columna objetivo contradice la decisión verificada del supervisor.")
    if len(datos) > MAX_FILAS_MODELO:
        raise ValueError(f"El laboratorio limita el entrenamiento a {MAX_FILAS_MODELO} filas.")
    perfiles = perfilar_csv(datos)
    reporte: dict[str, Any] = {
        "formato": "nexus-informe-csv-v1",
        "estado": "iniciado",
        "conjunto_datos": {
            "filas": int(len(datos)),
            "columnas": int(len(datos.columns)),
            "duplicados": int(datos.duplicated().sum()),
            "perfil_columnas": [perfil.model_dump(mode="json") for perfil in perfiles],
        },
        "objetivo": None,
        "decision_supervisor": decision_supervisor,
        "preprocesamiento": None,
        "experimentos": [],
        "modelo_seleccionado": None,
        "metricas_holdout": None,
        "auditorias": {},
        "auditorias_requeridas": ["bug_hunter", "adversarial_agent", "evaluador_modelos", "revisor_codigo"]
        if decision_supervisor is not None
        else ["bug_hunter", "adversarial_agent"],
        "limitaciones": [
            "La evaluación es un holdout aleatorio; no sustituye una validación temporal o causal.",
            "La auditoría adversarial separa ruido gaussiano (sigma basado en train) y extremos univariados "
            "(mediana ± 10 IQR de train); sus umbrales son heurísticos sobre caída absoluta de score.",
            "La inferencia carga únicamente el joblib generado por NEXUS tras validar auditorías y hashes.",
        ],
    }
    autor_confirmacion = "El usuario"
    if decision_supervisor and decision_supervisor.get("fuente_decision") == "nemotron":
        tipo_nemotron = decision_supervisor.get("tipo_problema")
        if not isinstance(tipo_nemotron, str):
            raise ValueError("Nemotron no seleccionó un tipo de problema verificable.")
        tipo_validado = TipoProblema(tipo_nemotron)
        if confirmar_problema is not None and confirmar_problema != tipo_validado:
            raise ValueError("El tipo de problema de Nemotron contradice la confirmación explícita del usuario.")
        confirmar_problema = tipo_validado
        autor_confirmacion = "El supervisor Nemotron"
    recomendacion = recomendar_problema(
        datos,
        columna_objetivo,
        confirmar_problema,
        autor_confirmacion=autor_confirmacion,
    )
    reporte["objetivo"] = recomendacion.model_dump(mode="json")
    ruta_segura = configuracion.ruta_confinada(ruta_csv)
    hash_dataset = hashlib.sha256(ruta_segura.read_bytes()).hexdigest()
    reporte["identificador_dataset_sha256"] = hash_dataset
    reporte["configuracion_experimento"] = {
        "semilla": semilla,
        "presupuesto_experimentos": presupuesto_experimentos,
        "presupuesto_segundos": configuracion.max_segundos,
        "max_agentes_concurrentes": configuracion.max_agentes_concurrentes,
        "limite_hilos_numericos": 1,
        "maximo_filas": MAX_FILAS_MODELO,
        "maximo_categorias_por_variable": MAX_CATEGORIAS,
        "versiones": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
            "threadpoolctl": threadpoolctl.__version__,
        },
    }
    contexto.inicializar(
        ruta_csv=ruta_declarada,
        datos=datos,
        columna_objetivo=columna_objetivo,
        columna_grupo=columna_grupo,
        directorio_experimento=directorio_experimento,
        reporte=reporte,
    )
    if recomendacion.tipo_confirmado is None:
        reporte["estado"] = "requiere_confirmacion"
        _guardar_informe(directorio_experimento, reporte)
        return ResultadoAgente(
            agente="ingeniero_ml",
            estado=EstadoResultado.SIN_EVIDENCIA,
            resumen="CSV perfilado. Seleccione la columna objetivo y confirme la tarea cuando sea ambigua.",
            evidencias=[
                Evidencia(
                    fuente="informe_csv.json", extracto="El informe estructurado conserva el perfil y los motivos."
                ),
                Evidencia(
                    fuente="informe_csv.md", extracto="El informe legible en español solicita objetivo y confirmación."
                ),
            ],
            metricas={"filas": len(datos), "columnas": len(datos.columns), "entrenamiento_realizado": False},
        )
    if columna_objetivo is None:
        raise ValueError("Seleccione --columna-objetivo para entrenar.")
    tipo = recomendacion.tipo_confirmado
    clases = recomendacion.clases_observadas or 0
    if tipo == TipoProblema.CLASIFICACION_BINARIA and clases != 2:
        raise ValueError("La clasificación binaria requiere exactamente dos clases.")
    if tipo == TipoProblema.CLASIFICACION_MULTICLASE and clases < 3:
        raise ValueError("La clasificación multiclase requiere al menos tres clases.")
    if tipo == TipoProblema.REGRESION and not pd.api.types.is_numeric_dtype(datos[columna_objetivo]):
        raise ValueError("La regresión requiere una columna objetivo numérica.")
    if tipo != TipoProblema.REGRESION and clases > MAX_CLASES:
        raise ValueError(f"La clasificación está limitada a {MAX_CLASES} clases.")

    riesgos_particion = _detectar_dependencia_particion(datos, columna_objetivo, columna_grupo, columna_tiempo)
    if riesgos_particion:
        reporte["estado"] = "requiere_particion_especial"
        reporte["particion_bloqueada"] = riesgos_particion
        reporte["limitaciones"].extend(riesgos_particion)
        _guardar_informe(directorio_experimento, reporte)
        return ResultadoAgente(
            agente="ingeniero_ml",
            estado=EstadoResultado.SIN_EVIDENCIA,
            resumen=(
                "No se entrenó: se detectó posible dependencia temporal o por grupos y la validación "
                "aleatoria no sería segura para este caso."
            ),
            evidencias=[
                Evidencia(fuente="perfil de columnas", extracto="; ".join(riesgos_particion)[:1200])
            ],
            metricas={"entrenamiento_realizado": False, "requiere_particion_especial": True},
        )

    x, y, numericas_iniciales, categoricas_iniciales, duplicados, filas_invalidas = _preparar_variables(
        datos, columna_objetivo, columna_grupo
    )
    if len(x) < 10:
        reporte["estado"] = "datos_insuficientes"
        reporte["limitaciones"].append("Se requieren al menos 10 filas utilizables.")
        _guardar_informe(directorio_experimento, reporte)
        return ResultadoAgente(
            agente="ingeniero_ml",
            estado=EstadoResultado.SIN_EVIDENCIA,
            resumen="CSV perfilado, pero quedan menos de 10 filas utilizables para evaluar modelos.",
            evidencias=[
                Evidencia(fuente="informe_csv.json", extracto="No se entrenó ni seleccionó modelo."),
                Evidencia(fuente="informe_csv.md", extracto="El informe legible detalla el tamaño insuficiente."),
            ],
            metricas={"filas_utilizables": len(x), "entrenamiento_realizado": False},
        )
    if tipo != TipoProblema.REGRESION and int(y.value_counts().min()) < 3:
        raise ValueError("Cada clase requiere tres ejemplos como mínimo para holdout y validación cruzada.")
    if tipo == TipoProblema.REGRESION and not pd.api.types.is_numeric_dtype(y):
        raise ValueError("No se pudo convertir el objetivo a una magnitud numérica.")

    test_size: float = 0.25
    if tipo != TipoProblema.REGRESION:
        test_size = max(test_size, len(y.value_counts()) / len(y))
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=semilla,
        stratify=y if tipo != TipoProblema.REGRESION else None,
    )
    # La selección supervisada y las reglas aprendidas de las columnas se fijan con train.
    tabla_train = x_train.copy()
    tabla_train[columna_objetivo] = y_train
    fugas = _columnas_fuga(tabla_train, columna_objetivo, set())
    constantes: list[str] = []
    identificadores: list[str] = []
    for nombre in map(str, x_train.columns):
        if nombre in fugas:
            continue
        serie_train = x_train[nombre]
        if serie_train.nunique(dropna=True) <= 1:
            constantes.append(nombre)
            continue
        identificador, _ = es_posible_identificador(nombre, serie_train, len(x_train))
        if identificador:
            identificadores.append(nombre)
    excluidas = set(fugas) | set(constantes) | set(identificadores)
    x_train = x_train.drop(columns=list(excluidas), errors="ignore")
    x_test = x_test.drop(columns=list(excluidas), errors="ignore")
    numericas = [nombre for nombre in numericas_iniciales if nombre in x_train.columns]
    categoricas = [nombre for nombre in categoricas_iniciales if nombre in x_train.columns]
    if x_train.shape[1] == 0:
        raise ValueError("Train no dejó predictores tras excluir fugas, identificadores y columnas constantes.")
    reporte["preprocesamiento"] = {
        "filas_utilizables": int(len(x)),
        "filas_invalidas_excluidas": filas_invalidas,
        "filas_duplicadas_excluidas": duplicados,
        "predictores_numericos": numericas,
        "predictores_categoricos": categoricas,
        "orden_predictores": list(x_train.columns),
        "columnas_constantes_excluidas": constantes,
        "columnas_identificadoras_excluidas": identificadores,
        "columnas_fuga_excluidas_en_train": fugas,
        "columna_grupo_excluida": columna_grupo if columna_grupo in datos.columns else None,
        "imputacion_numerica": "mediana; ajustada dentro de train/fold",
        "escalado": "MinMaxScaler(clip=True); extremos limitados al rango de train/fold",
        "imputacion_categorica": "moda; ajustada dentro de train/fold",
        "codificacion": f"OneHotEncoder(handle_unknown=ignore, max_categories={MAX_CATEGORIAS})",
        "separacion": "holdout antes de selección y CV; transformaciones ajustadas dentro de Pipeline",
    }
    if tipo == TipoProblema.REGRESION:
        pliegues: Any = KFold(n_splits=min(3, len(x_train)), shuffle=True, random_state=semilla)
        puntuacion = "neg_mean_absolute_error"
    else:
        n_splits = min(3, int(y_train.value_counts().min()))
        pliegues = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=semilla)
        puntuacion = "f1_macro"
    reporte["configuracion_experimento"]["particion"] = {
        "test_size": test_size,
        "random_state": semilla,
        "estratificada": tipo != TipoProblema.REGRESION,
        "cv_splitter": "StratifiedKFold" if tipo != TipoProblema.REGRESION else "KFold",
        "cv_folds": int(pliegues.get_n_splits()),
        "cv_random_state": semilla,
        "cv_scoring": puntuacion,
    }
    dimensiones_aprox = len(numericas) + min(
        sum(int(x[nombre].nunique()) for nombre in categoricas),
        MAX_CATEGORIAS * len(categoricas),
    )
    candidatos = _candidatos(tipo, len(x_train), dimensiones_aprox, presupuesto_experimentos, semilla)
    if not candidatos:
        raise ValueError("No hay candidatos compatibles con el presupuesto y las dimensiones del dataset.")
    limite = time.monotonic() + configuracion.max_segundos
    experimentos: list[dict[str, Any]] = []
    with threadpool_limits(limits=1):
        for nombre, estimador in candidatos:
            if time.monotonic() >= limite:
                experimentos.append({"modelo": nombre, "estado": "omitido_por_limite_temporal"})
                break
            inicio = time.monotonic()
            pipeline = _crear_pipeline(estimador, numericas, categoricas)
            try:
                with warnings.catch_warnings(record=True) as avisos:
                    warnings.simplefilter("always")
                    puntuaciones = cross_val_score(
                        pipeline,
                        x_train,
                        y_train,
                        cv=pliegues,
                        scoring=puntuacion,
                        n_jobs=1,
                        error_score=np.nan,
                    )
                validas = puntuaciones[np.isfinite(puntuaciones)]
                if len(validas) != len(puntuaciones) or not len(validas):
                    raise ValueError("Uno o más folds no produjeron una puntuación finita.")
                media = float(np.mean(validas))
                desviacion = float(np.std(validas))
                experimentos.append(
                    {
                        "modelo": nombre,
                        "clase_estimador": type(estimador).__name__,
                        "estado": "completado",
                        "metricas_cv": {"media": media, "desviacion": desviacion, "puntuacion": puntuacion},
                        "segundos": round(time.monotonic() - inicio, 4),
                        "parametros": _json_seguro(estimador.get_params(deep=False)),
                        "advertencias": [
                            {"tipo": type(aviso.message).__name__, "detalle": str(aviso.message)[:300]}
                            for aviso in avisos
                        ],
                    }
                )
            except Exception as error:
                experimentos.append(
                    {
                        "modelo": nombre,
                        "estado": "fallido",
                        "tipo_error": type(error).__name__,
                        "detalle": str(redactar(str(error)))[:500],
                        "segundos": round(time.monotonic() - inicio, 4),
                    }
                )
    reporte["experimentos"] = experimentos
    elegibles = [item for item in experimentos if item.get("estado") == "completado"]
    if not elegibles:
        reporte["estado"] = "sin_modelo_valido"
        _guardar_informe(directorio_experimento, reporte)
        return ResultadoAgente(
            agente="ingeniero_ml",
            estado=EstadoResultado.ERROR,
            resumen="Ningún candidato terminó validación cruzada con métricas finitas.",
            evidencias=[Evidencia(fuente="informe_csv.json", extracto="El informe registra los candidatos fallidos.")],
        )
    ganador = max(elegibles, key=lambda item: float(item["metricas_cv"]["media"]))
    mejor_nombre = str(ganador["modelo"])
    estimador_ganador = next(modelo for nombre, modelo in candidatos if nombre == mejor_nombre)
    modelo_final = _crear_pipeline(estimador_ganador, numericas, categoricas)
    with warnings.catch_warnings(record=True) as avisos_ajuste_final:
        warnings.simplefilter("always")
        with threadpool_limits(limits=1):
            modelo_final.fit(x_train, y_train)
            metricas_holdout = _evaluar_holdout(modelo_final, x_test, y_test, tipo)
    nombre_baseline = "Regresión lineal" if tipo == TipoProblema.REGRESION else "Regresión logística"
    baseline_experimento = next((item for item in elegibles if item.get("modelo") == nombre_baseline), None)
    if baseline_experimento is None:
        raise RuntimeError("El catálogo no produjo el baseline convencional requerido para el benchmark.")
    baseline_estimador = next(
        estimador for nombre, estimador in candidatos if nombre == baseline_experimento["modelo"]
    )
    inicio_baseline = time.monotonic()
    modelo_baseline = _crear_pipeline(baseline_estimador, numericas, categoricas)
    with warnings.catch_warnings(record=True) as avisos_baseline:
        warnings.simplefilter("always")
        with threadpool_limits(limits=1):
            modelo_baseline.fit(x_train, y_train)
            metricas_baseline = _evaluar_holdout(modelo_baseline, x_test, y_test, tipo)
    segundos_baseline_holdout = round(time.monotonic() - inicio_baseline, 4)
    cv = ganador["metricas_cv"]
    generalizacion = evaluar_generalizacion(modelo_final, x_train, y_train, x_test, y_test)
    sesion = contexto.requerir_sesion(ruta_declarada, columna_objetivo, columna_grupo)
    sesion.modelo = modelo_final
    sesion.x_entrenamiento = x_train
    sesion.y_entrenamiento = y_train
    sesion.x_prueba = x_test
    sesion.y_prueba = y_test
    sesion.semilla = semilla
    reporte["modelo_seleccionado"] = {
        "nombre": mejor_nombre,
        "clase_estimador": type(estimador_ganador).__name__,
        "parametros": _json_seguro(estimador_ganador.get_params(deep=False)),
        "criterio": "mayor puntuación media de validación cruzada en la partición train",
        "ajuste_final": "entrenado en train; holdout reservado para evaluación",
    }
    metricas_cv = (
        {"mae_media_cv": float(-cv["media"]), "variabilidad_mae_cv": float(cv["desviacion"])}
        if tipo == TipoProblema.REGRESION
        else {"f1_macro_media_cv": float(cv["media"]), "variabilidad_cv": float(cv["desviacion"])}
    )
    reporte["metricas_holdout"] = {
        **metricas_holdout,
        **metricas_cv,
        "generalizacion": generalizacion,
    }
    reporte["benchmark_convencional"] = {
        "referencia": "Pipeline Scikit-learn lineal estándar con idénticos train, folds, preprocesamiento y holdout.",
        "baseline": baseline_experimento["modelo"],
        "metricas_cv_baseline": baseline_experimento["metricas_cv"],
        "metricas_holdout_baseline": metricas_baseline,
        "segundos_cv_baseline": baseline_experimento.get("segundos"),
        "segundos_ajuste_holdout_baseline": segundos_baseline_holdout,
        "seleccion": "El baseline se midió como referencia después de fijar el ganador por CV; no selecciona modelos.",
        "comparacion": (
            "Mismas filas y métricas; el tiempo del laboratorio también incluye selección, auditorías "
            "y publicación."
        ),
        "advertencias_ajuste": [
            {"tipo": type(aviso.message).__name__, "detalle": str(aviso.message)[:300]}
            for aviso in avisos_baseline
        ],
    }
    reporte["advertencias_ajuste_final"] = [
        {"tipo": type(aviso.message).__name__, "detalle": str(aviso.message)[:300]}
        for aviso in avisos_ajuste_final
    ]
    modelo_estado = {
        "formato": "nexus-modelo-tabular-json-v1",
        "no_ejecutable": True,
        "dataset_sha256": hash_dataset,
        "columna_objetivo": columna_objetivo,
        "tipo_problema": tipo.value,
        "semilla": semilla,
        "preprocesamiento": _estado_preprocesamiento(modelo_final),
        "estimador": _estado_estimador(modelo_final.named_steps["estimador"]),
        "metricas_holdout": metricas_holdout,
        "versiones": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "threadpoolctl": threadpoolctl.__version__,
        },
    }
    contenido_modelo = json.dumps(
        _json_seguro(modelo_estado), ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    if len(contenido_modelo.encode("utf-8")) > MAX_BYTES_MODELO_JSON:
        raise ValueError(f"El artefacto JSON supera {MAX_BYTES_MODELO_JSON} bytes.")
    _escribir_privado(directorio_experimento / "modelo.json", contenido_modelo)
    hash_modelo = hashlib.sha256((directorio_experimento / "modelo.json").read_bytes()).hexdigest()
    ruta_modelo_joblib = directorio_experimento / "modelo.joblib"
    joblib.dump(modelo_final, ruta_modelo_joblib, compress=3)
    os.chmod(ruta_modelo_joblib, 0o600)
    codigo_reproducible = crear_codigo_reproducible(reporte, ruta_segura.name)
    ruta_codigo_reproducible = directorio_experimento / "reproducir.py"
    _escribir_privado(ruta_codigo_reproducible, codigo_reproducible)
    contexto.registrar_codigo_reproducible(codigo_reproducible)
    contenido_dependencias = versiones_reproduccion(reporte["configuracion_experimento"]["versiones"])
    _escribir_privado(directorio_experimento / "requirements.txt", contenido_dependencias)
    hash_joblib = hashlib.sha256(ruta_modelo_joblib.read_bytes()).hexdigest()
    hash_codigo = hashlib.sha256(ruta_codigo_reproducible.read_bytes()).hexdigest()
    reporte["exportacion"] = {
        "archivo": "modelo.json",
        "formato": modelo_estado["formato"],
        "no_ejecutable": True,
        "sha256": hash_modelo,
        "cargador_nexus_disponible": False,
        "modelo_entrenado": {"archivo": "modelo.joblib", "sha256": hash_joblib, "permisos": "0600"},
        "codigo_reproducible": {"archivo": "reproducir.py", "sha256": hash_codigo},
        "dependencias": "requirements.txt",
    }
    reporte["artefactos"] = {
        "modelo_joblib_sha256": hash_joblib,
        "fuente_sha256": hash_codigo,
        "fuente_ast": "pendiente_de_revision",
    }
    reporte["limitaciones"].append(
        "modelo.joblib es un artefacto ejecutable generado por esta ejecución; no cargue archivos joblib externos."
    )
    reporte["estado"] = "pendiente_auditorias"
    reporte["auditorias_pendientes"] = list(reporte["auditorias_requeridas"])
    _guardar_informe(directorio_experimento, reporte)
    metricas_resultado: dict[str, float | int | str | bool | None] = {
        "filas": int(len(datos)),
        "filas_entrenamiento": int(len(x_train)),
        "filas_prueba": int(len(x_test)),
        "modelo": mejor_nombre,
        "tipo_problema": tipo.value,
        "semilla": semilla,
        "experimentos_completados": len(elegibles),
        "f1_macro": metricas_holdout.get("f1_macro"),
        "accuracy": metricas_holdout.get("accuracy"),
        "mae": metricas_holdout.get("mae"),
        "rmse": metricas_holdout.get("rmse"),
        "r2": metricas_holdout.get("r2"),
        "brecha_score": generalizacion["brecha_score"],
        "modelo_sha256": hash_modelo,
        "modelo_joblib_sha256": hash_joblib,
    }
    return ResultadoAgente(
        agente="ingeniero_ml",
        estado=EstadoResultado.COMPLETADO,
        resumen=(
            f"Entrenamiento CSV completado: {tipo.value}; {len(elegibles)} candidatos con CV; "
            f"seleccionado {mejor_nombre}. Las auditorías independientes están pendientes."
        ),
        evidencias=[
            Evidencia(fuente="informe_csv.json", extracto="Perfil, candidatos, evaluación holdout y auditorías."),
            Evidencia(fuente="informe_csv.md", extracto="Informe en español con comparación, métricas y hallazgos."),
            Evidencia(fuente="modelo.json", extracto=f"Estado JSON data-only; SHA-256 {hash_modelo[:16]}…"),
            Evidencia(fuente="CSV de entrada", extracto=f"SHA-256 {hash_dataset}; el original no se modificó."),
            Evidencia(
                fuente="validación cruzada",
                extracto=f"criterio={puntuacion}; media={float(cv['media']):.4f}; folds={pliegues.get_n_splits()}",
            ),
        ],
        metricas=metricas_resultado,
    )


def herramienta_laboratorio_csv(
    configuracion: Configuracion,
    directorio_experimento: Path | None,
    contexto: ContextoLaboratorioCSV,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Manejador protegido que solo opera dentro de un experimento NEXUS aislado."""

    def ejecutar(parametros: dict[str, Any]) -> dict[str, Any]:
        ruta = parametros.get("csv")
        if not isinstance(ruta, str) or not ruta:
            raise ValueError("El laboratorio requiere la ruta --csv dentro del proyecto.")
        if directorio_experimento is None:
            raise ValueError("El laboratorio CSV requiere el directorio privado de un experimento NEXUS.")
        ruta_segura = configuracion.ruta_confinada(ruta)
        datos = leer_csv_seguro(configuracion, ruta)
        valor_tipo = parametros.get("confirmar_problema")
        tipo = TipoProblema(valor_tipo) if isinstance(valor_tipo, str) and valor_tipo else None
        resultado = ejecutar_laboratorio_csv(
            datos,
            ruta_csv=ruta_segura,
            configuracion=configuracion,
            directorio_experimento=directorio_experimento,
            ruta_declarada=ruta,
            columna_objetivo=parametros.get("columna_objetivo"),
            contexto=contexto,
            confirmar_problema=tipo,
            columna_grupo=parametros.get("columna_grupo"),
            columna_tiempo=parametros.get("columna_tiempo"),
            presupuesto_experimentos=int(parametros.get("presupuesto_experimentos", 5)),
            semilla=int(parametros.get("semilla", 42)),
        )
        return resultado.model_dump(mode="json")

    return ejecutar


def herramienta_auditoria_csv_laboratorio(
    contexto: ContextoLaboratorioCSV,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Auditor independiente de datos que consulta solo la sesión confirmada."""

    def ejecutar(parametros: dict[str, Any]) -> dict[str, Any]:
        ruta = str(parametros["csv"])
        objetivo_valor = parametros.get("columna_objetivo")
        objetivo = str(objetivo_valor) if objetivo_valor else None
        sesion = contexto.requerir_sesion(ruta, objetivo, None)
        hallazgos = auditar_dataframe(sesion.datos, sesion.columna_objetivo)
        hallazgos = [
            hallazgo
            if hallazgo.evidencias
            else hallazgo.model_copy(
                update={
                    "evidencias": [
                        Evidencia(
                            fuente="DataFrame",
                            extracto=(
                                f"filas={len(sesion.datos)}, columnas={len(sesion.datos.columns)}, "
                                f"condicion={hallazgo.codigo}"
                            ),
                        )
                    ]
                }
            )
            for hallazgo in hallazgos
        ]
        resultado = ResultadoAgente(
            agente="bug_hunter",
            estado=EstadoResultado.COMPLETADO,
            resumen=f"Bug Hunter auditó el CSV sin modificarlo: {len(hallazgos)} hallazgos con evidencia.",
            hallazgos=hallazgos,
            evidencias=[evidencia for hallazgo in hallazgos for evidencia in hallazgo.evidencias],
            metricas={"filas": len(sesion.datos), "columnas": len(sesion.datos.columns), "hallazgos": len(hallazgos)},
        )
        contexto.guardar_auditoria(
            "bug_hunter",
            {"agente": "bug_hunter", "hallazgos": [hallazgo.model_dump(mode="json") for hallazgo in hallazgos]},
        )
        return resultado.model_dump(mode="json")

    return ejecutar


def herramienta_auditoria_adversarial_csv(
    contexto: ContextoLaboratorioCSV,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Auditor independiente de robustez que recibe el estimador en memoria en modo de solo lectura."""

    def ejecutar(parametros: dict[str, Any]) -> dict[str, Any]:
        ruta_valor = parametros.get("csv")
        if not isinstance(ruta_valor, str):
            raise ValueError("La auditoría adversarial necesita el CSV del laboratorio activo.")
        objetivo_valor = parametros.get("columna_objetivo")
        grupo_valor = parametros.get("columna_grupo")
        objetivo = str(objetivo_valor) if objetivo_valor else None
        grupo = str(grupo_valor) if grupo_valor else None
        sesion = contexto.requerir_sesion(ruta_valor, objetivo, grupo)
        con_modelo = (
            sesion.modelo is not None
            and sesion.x_entrenamiento is not None
            and sesion.y_entrenamiento is not None
            and sesion.x_prueba is not None
            and sesion.y_prueba is not None
        )
        auditoria = auditar_datos(
            sesion.datos,
            sesion.columna_objetivo,
            sesion.columna_grupo,
            modelo=sesion.modelo if con_modelo else None,
            x_entrenamiento=sesion.x_entrenamiento if con_modelo else None,
            y_entrenamiento=sesion.y_entrenamiento if con_modelo else None,
            x_prueba=sesion.x_prueba if con_modelo else None,
            y_prueba=sesion.y_prueba if con_modelo else None,
            semilla=sesion.semilla,
        )
        robustez: dict[str, Any] | None = None
        if con_modelo and sesion.modelo is not None and sesion.x_prueba is not None and sesion.y_prueba is not None:
            try:
                robustez = evaluar_robustez_controlada(
                    sesion.modelo,
                    sesion.x_prueba,
                    sesion.y_prueba,
                    x_referencia_train=sesion.x_entrenamiento,
                    semilla=sesion.semilla,
                )
                auditoria.hallazgos.extend(_hallazgo_robustez(robustez))
            except ValueError as error:
                auditoria.hallazgos.append(
                    Hallazgo(
                        codigo="ADV_PERTURBACION_NO_APLICABLE",
                        severidad="informativa",
                        titulo="Perturbación numérica no aplicable",
                        detalle=f"{type(error).__name__}: {error}",
                        evidencias=[
                            Evidencia(
                                fuente="auditoría adversarial",
                                extracto=f"Parámetros y causa: {type(error).__name__}: {error}",
                            )
                        ],
                    )
                )
        sensibilidad_extremos: dict[str, Any] | None = None
        if (
            sesion.modelo is not None
            and sesion.x_entrenamiento is not None
            and sesion.x_prueba is not None
            and sesion.y_prueba is not None
        ):
            try:
                sensibilidad_extremos = evaluar_sensibilidad_extremos(
                    sesion.modelo,
                    sesion.x_entrenamiento,
                    sesion.x_prueba,
                    sesion.y_prueba,
                )
                auditoria.hallazgos.extend(_hallazgo_extremos(sensibilidad_extremos))
            except ValueError as error:
                auditoria.hallazgos.append(
                    Hallazgo(
                        codigo="ADV_EXTREMOS_NO_APLICABLE",
                        severidad="informativa",
                        titulo="Prueba de valores extremos no aplicable",
                        detalle=f"{type(error).__name__}: {error}",
                        evidencias=[
                            Evidencia(
                                fuente="auditoría adversarial",
                                extracto=f"Parámetros y causa: {type(error).__name__}: {error}",
                            )
                        ],
                    )
                )
        auditoria.metricas["hallazgos"] = len(auditoria.hallazgos)
        auditoria.resumen = (
            f"Auditoría adversarial completada: {len(auditoria.hallazgos)} hallazgos con evidencia; "
            f"modelo evaluado={con_modelo}."
        )
        contexto.guardar_auditoria(
            "adversarial_agent",
            {
                "agente": "adversarial_agent",
                "hallazgos": [hallazgo.model_dump(mode="json") for hallazgo in auditoria.hallazgos],
                "metricas": auditoria.metricas,
                "generalizacion": (
                    {
                        "score_entrenamiento": auditoria.metricas["score_entrenamiento"],
                        "score_prueba": auditoria.metricas["score_prueba"],
                        "brecha_score": auditoria.metricas["brecha_generalizacion"],
                        "filas_entrenamiento": auditoria.metricas["filas_entrenamiento"],
                        "filas_prueba": auditoria.metricas["filas_prueba"],
                    }
                    if con_modelo
                    else None
                ),
                "robustez_perturbacion": robustez,
                "sensibilidad_valores_extremos": sensibilidad_extremos,
            },
        )
        if robustez is not None:
            auditoria.metricas["caida_score_perturbacion"] = float(robustez["caida_score"])
        return auditoria.model_dump(mode="json")

    return ejecutar
