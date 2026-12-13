import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression

from nexus_ml_lab.agentes.adversarial_agent import (
    auditar_datos,
    evaluar_generalizacion,
    evaluar_robustez_controlada,
    evaluar_sensibilidad_extremos,
)


def test_agente_adversarial_reporta_fuga_y_diferencia_descriptiva() -> None:
    datos = pd.DataFrame(
        {
            "variable": [0, 0, 1, 1],
            "etiqueta": [0, 0, 1, 1],
            "grupo": ["a", "a", "b", "b"],
        }
    )
    resultado = auditar_datos(datos, "etiqueta", "grupo")
    codigos = {hallazgo.codigo for hallazgo in resultado.hallazgos}
    assert "ADV_FUGA_OBJETIVO" in codigos
    assert "ADV_DISPARIDAD_DATOS" in codigos
    assert "ADV_MODELO_NO_PROVISTO" in codigos
    assert all(hallazgo.evidencias for hallazgo in resultado.hallazgos)
    disparidad = next(hallazgo for hallazgo in resultado.hallazgos if hallazgo.codigo == "ADV_DISPARIDAD_DATOS")
    assert "grupo_1" in disparidad.evidencias[0].extracto
    assert "grupo_2" in disparidad.evidencias[0].extracto
    assert "; a:" not in disparidad.evidencias[0].extracto


def test_api_mide_robustez_y_brecha_con_estimador_real() -> None:
    datos = pd.DataFrame({"x": np.arange(40, dtype=float)})
    etiquetas = (datos["x"] > 19).astype(int)
    x_train, x_test = datos.iloc[:30], datos.iloc[30:]
    y_train, y_test = etiquetas.iloc[:30], etiquetas.iloc[30:]
    modelo = LogisticRegression().fit(x_train, y_train)
    robustez = evaluar_robustez_controlada(modelo, x_test, y_test, intensidad=0.02, semilla=5)
    generalizacion = evaluar_generalizacion(modelo, x_train, y_train, x_test, y_test)
    assert np.isfinite(robustez["score_perturbado"])
    assert robustez["observaciones"] == len(x_test)
    assert generalizacion["filas_entrenamiento"] == len(x_train)
    assert np.isfinite(generalizacion["brecha_score"])


def test_prueba_de_extremos_usa_train_y_no_modifica_holdout() -> None:
    x_train = pd.DataFrame({"x": np.linspace(-2.0, 2.0, 80)})
    y_train = (x_train["x"] > 0).astype(int)
    x_test = pd.DataFrame({"x": [-0.8, 0.2, 0.5, -0.1, 1.2, -1.0, 0.4, 0.8, -0.3, 0.1]})
    y_test = (x_test["x"] > 0).astype(int)
    original = x_test.copy(deep=True)
    modelo = LogisticRegression().fit(x_train, y_train)

    resultado = evaluar_sensibilidad_extremos(modelo, x_train, x_test, y_test)

    assert np.isfinite(resultado["score_extremos"])
    assert resultado["filas_alteradas_por_columna"] == 1
    assert resultado["multiplicador_iqr"] == 10.0
    pd.testing.assert_frame_equal(x_test, original)


def test_prueba_de_extremos_acepta_predictores_enteros_y_no_modifica_holdout() -> None:
    x_train = pd.DataFrame({"conteo": np.arange(80, dtype=np.int64)})
    y_train = 1.5 * x_train["conteo"] + 2.0
    x_test = pd.DataFrame({"conteo": np.arange(80, 90, dtype=np.int64)})
    y_test = 1.5 * x_test["conteo"] + 2.0
    original = x_test.copy(deep=True)
    modelo = LinearRegression().fit(x_train, y_train)

    resultado = evaluar_sensibilidad_extremos(modelo, x_train, x_test, y_test)

    assert np.isfinite(resultado["score_extremos"])
    assert resultado["columnas_evaluadas"] == 1
    assert resultado["filas_alteradas_por_columna"] == 1
    pd.testing.assert_frame_equal(x_test, original)
