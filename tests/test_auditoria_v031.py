"""Pruebas de sensibilidad adversarial y controles de integridad v0.3.1."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from nexus_ml_lab.agentes.adversarial_agent import evaluar_robustez_controlada, evaluar_sensibilidad_extremos
from nexus_ml_lab.agentes.ingeniero_ml.entrega_csv import crear_manifiesto_sha256, verificar_manifiesto_sha256
from nexus_ml_lab.agentes.ingeniero_ml.laboratorio_csv import _hallazgo_extremos, _hallazgo_robustez


def test_ruido_gaussiano_usa_train_y_registra_antes_despues() -> None:
    generador = np.random.default_rng(510)
    x_train = pd.DataFrame({"senal": generador.normal(loc=2.0, scale=3.0, size=80)})
    y_train = 2.0 * x_train["senal"] + 1.0
    modelo = LinearRegression().fit(x_train, y_train)
    x_prueba = pd.DataFrame({"senal": np.linspace(0, 4, 20)})
    y_prueba = 2.0 * x_prueba["senal"] + 1.0

    resultado = evaluar_robustez_controlada(
        modelo,
        x_prueba,
        y_prueba,
        x_referencia_train=x_train,
        intensidad=0.05,
        semilla=9,
    )

    escala = float(x_train["senal"].std(ddof=0))
    assert resultado["tipo_perturbacion"] == "ruido_gaussiano_aditivo"
    assert resultado["metrica_score"] == "r2"
    assert resultado["score_base"] == 1.0
    assert resultado["columnas_perturbadas"][0]["desviacion_std_train"] == escala
    assert resultado["columnas_perturbadas"][0]["sigma_ruido"] == 0.05 * escala
    assert resultado["score_perturbado"] < resultado["score_base"]
    assert resultado["caida_score"] == resultado["score_base"] - resultado["score_perturbado"]
    assert resultado["calibracion_perturbacion"] == "desviación estándar de train"


def test_extremos_separados_registran_cada_columna_y_estadisticas_train() -> None:
    generador = np.random.default_rng(511)
    train = pd.DataFrame({"x": generador.normal(size=80), "z": generador.normal(scale=2, size=80)})
    y_train = 2.0 * train["x"] - train["z"]
    modelo = LinearRegression().fit(train, y_train)
    holdout = pd.DataFrame({"x": generador.normal(size=20), "z": generador.normal(scale=2, size=20)})
    esperado = 2.0 * holdout["x"] - holdout["z"]

    resultado = evaluar_sensibilidad_extremos(modelo, train, holdout, esperado)

    assert resultado["tipo_perturbacion"] == "inyeccion_univariada_valores_extremos"
    assert resultado["metrica_score"] == "r2"
    assert resultado["score_base"] == 1.0
    assert resultado["columnas_evaluadas"] == 2
    assert resultado["columna_peor_caso"] in {"x", "z"}
    assert resultado["direcciones_probadas"] == ["inferior", "superior"]
    assert len(resultado["resultados_por_columna"]) == 4
    for registro in resultado["resultados_por_columna"]:
        assert registro["score_base"] == resultado["score_base"]
        assert registro["caida_score"] == registro["score_base"] - registro["score_perturbado"]
        signo = -1.0 if registro["direccion"] == "inferior" else 1.0
        assert registro["valor_extremo"] == registro["mediana_train"] + signo * 10.0 * registro["iqr_train"]


def test_umbral_adversarial_es_explicito_y_no_alerta_mejoras_o_caidas_pequenas() -> None:
    base = {
        "score_base": 0.6,
        "score_perturbado": 0.6,
        "caida_score": 0.0,
        "metrica_score": "r2",
        "tipo_perturbacion": "ruido_gaussiano_aditivo",
        "observaciones": 12,
    }
    assert _hallazgo_robustez(base) == []
    assert _hallazgo_robustez({**base, "caida_score": -0.2}) == []
    assert _hallazgo_robustez({**base, "caida_score": 0.0999}) == []

    medio = _hallazgo_robustez({**base, "caida_score": 0.1})[0]
    alto = _hallazgo_extremos(
        {
            **base,
            "caida_score": 0.25,
            "score_extremos": 0.35,
            "columna_peor_caso": "variable_x",
            "tipo_perturbacion": "inyeccion_univariada_valores_extremos",
            "resultados_por_columna": [{"columna": "variable_x", "score_perturbado": 0.35}],
        }
    )[0]

    assert medio.severidad == "media"
    assert "0.10" in medio.detalle and "0.25" in medio.detalle and "R² puede ser negativo" in medio.detalle
    assert alto.severidad == "alta"
    assert "variable_x" in alto.detalle
    assert "score_base=0.6000" in alto.evidencias[0].extracto
    assert "score_extremos=0.3500" in alto.evidencias[0].extracto


def test_manifiesto_detecta_alteraciones_y_archivos_inesperados(tmp_path: Path) -> None:
    (tmp_path / "informe.txt").write_text("evidencia inicial\n", encoding="utf-8")
    (tmp_path / "modelo.json").write_text('{"no_ejecutable": true}\n', encoding="utf-8")
    manifiesto = crear_manifiesto_sha256(tmp_path)
    (tmp_path / "manifiesto_sha256.json").write_text(
        json.dumps(manifiesto, ensure_ascii=False), encoding="utf-8"
    )

    assert verificar_manifiesto_sha256(tmp_path) == {"valido": True, "errores": [], "archivos_verificados": 2}
    (tmp_path / "informe.txt").write_text("cambiado\n", encoding="utf-8")
    resultado = verificar_manifiesto_sha256(tmp_path)
    assert resultado["valido"] is False
    assert any("informe.txt" in error for error in resultado["errores"])

    (tmp_path / "informe.txt").write_text("evidencia inicial\n", encoding="utf-8")
    (tmp_path / "archivo_extra.txt").write_text("extra\n", encoding="utf-8")
    resultado_extra = verificar_manifiesto_sha256(tmp_path)
    assert resultado_extra["valido"] is False
    assert any("conjunto de archivos" in error for error in resultado_extra["errores"])
