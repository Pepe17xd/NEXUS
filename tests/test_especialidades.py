from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from sklearn.datasets import make_classification

from nexus_ml_lab.agentes.cientifico_datos import perfilar_datos
from nexus_ml_lab.agentes.especialista_aprendizaje_no_supervisado import agrupar_datos
from nexus_ml_lab.agentes.especialista_computer_vision import auditar_corpus_imagenes
from nexus_ml_lab.agentes.especialista_deep_learning import entrenar_mlp_tabular
from nexus_ml_lab.agentes.especialista_nlp import clasificar_texto
from nexus_ml_lab.agentes.especialista_optimizacion import optimizar_clasificador
from nexus_ml_lab.agentes.especialista_reinforcement_learning import entrenar_q_learning
from nexus_ml_lab.agentes.especialista_series_temporales import pronosticar_serie
from nexus_ml_lab.agentes.evaluador_modelos import evaluar_baselines
from nexus_ml_lab.agentes.ingeniero_ml import entrenar_baseline
from nexus_ml_lab.agentes.revisor_codigo import revisar_mantenibilidad
from nexus_ml_lab.configuracion import Configuracion
from nexus_ml_lab.modelos import EstadoResultado


def datos_clasificacion(filas: int = 90) -> pd.DataFrame:
    caracteristicas, etiquetas = make_classification(
        n_samples=filas,
        n_features=5,
        n_informative=4,
        n_redundant=0,
        random_state=23,
    )
    return pd.DataFrame(caracteristicas, columns=[f"x{indice}" for indice in range(5)]).assign(etiqueta=etiquetas)


def test_cientifico_datos_informa_ausentes_constantes_y_duplicados_sin_valores_crudos() -> None:
    datos = pd.DataFrame({"medida": [1.0, None, 1.0], "constante": [4, 4, 4]})

    resultado = perfilar_datos(datos)

    codigos = {hallazgo.codigo for hallazgo in resultado.hallazgos}
    assert {"EDA_VALORES_AUSENTES", "EDA_COLUMNA_CONSTANTE", "EDA_FILAS_DUPLICADAS"} <= codigos
    assert resultado.metricas["filas"] == 3
    assert "4, 4" not in resultado.model_dump_json()


def test_ingeniero_ml_entrena_baseline_clasificador_con_holdout() -> None:
    resultado = entrenar_baseline(datos_clasificacion(), "etiqueta")

    assert resultado.agente == "ingeniero_ml"
    assert resultado.metricas["tipo_problema"] == "clasificacion"
    assert 0.0 <= resultado.metricas["accuracy"] <= 1.0
    assert any(evidencia.linea_inicio is None for evidencia in resultado.evidencias)
    assert "no se serializa" in resultado.resumen


def test_deep_learning_entrena_mlp_de_dos_capas_y_devuelve_iteraciones() -> None:
    resultado = entrenar_mlp_tabular(datos_clasificacion(120), "etiqueta")

    assert resultado.agente == "especialista_deep_learning"
    assert resultado.metricas["modelo"] == "MLPClassifier"
    assert resultado.metricas["iteraciones"] > 0
    assert np.isfinite(resultado.metricas["accuracy"])


def test_computer_vision_verifica_imagenes_y_omite_archivos_corruptos(tmp_path: Path) -> None:
    carpeta = tmp_path / "imagenes" / "gatos"
    carpeta.mkdir(parents=True)
    Image.new("RGB", (8, 6), color=(1, 2, 3)).save(carpeta / "valida.png")
    (carpeta / "rota.png").write_bytes(b"no es una imagen")
    configuracion = Configuracion(raiz=tmp_path)

    resultado = auditar_corpus_imagenes(tmp_path / "imagenes", configuracion)

    assert resultado.metricas["imagenes_validas"] == 1
    assert resultado.metricas["imagenes_danadas"] == 1
    assert "no se ejecutó clasificación ni detección" in resultado.resumen.lower()


def test_computer_vision_rechaza_directorio_fuera_del_proyecto(tmp_path: Path) -> None:
    fuera = tmp_path.parent / f"{tmp_path.name}-fuera"
    fuera.mkdir()
    with pytest.raises(PermissionError):
        auditar_corpus_imagenes(fuera, Configuracion(raiz=tmp_path))


def test_nlp_entrena_tfidf_sin_exponer_textos_del_dataset() -> None:
    datos = pd.DataFrame(
        {
            "texto": ["gato doméstico maúlla" if indice % 2 == 0 else "perro corre parque" for indice in range(48)],
            "etiqueta": ["gato" if indice % 2 == 0 else "perro" for indice in range(48)],
        }
    )

    resultado = clasificar_texto(datos, "texto", "etiqueta")

    assert resultado.agente == "especialista_nlp"
    assert 0.0 <= resultado.metricas["accuracy"] <= 1.0
    assert "gato doméstico" not in resultado.model_dump_json()


def test_reinforcement_learning_es_reproducible_y_respeta_presupuesto() -> None:
    primero = entrenar_q_learning(episodios=300, tamanio_grilla=4, semilla=9)
    segundo = entrenar_q_learning(episodios=300, tamanio_grilla=4, semilla=9)

    assert primero.metricas == segundo.metricas
    assert primero.metricas["tasa_exito_ultimos_100"] >= 0.9
    with pytest.raises(ValueError, match="episodios"):
        entrenar_q_learning(episodios=5000)


def test_series_temporales_usa_corte_cronologico_y_detecta_tiempos_duplicados() -> None:
    datos = pd.DataFrame(
        {
            "fecha": pd.date_range("2026-01-01", periods=40, freq="D").astype(str),
            "ventas": np.arange(40, dtype=float) * 1.5 + 2,
        }
    )
    resultado = pronosticar_serie(datos, "fecha", "ventas")
    assert resultado.metricas["horizonte"] >= 1
    assert resultado.metricas["mae"] < 1e-8
    assert "primer_test=2026-" in resultado.evidencias[0].extracto

    datos.loc[1, "fecha"] = datos.loc[0, "fecha"]
    with pytest.raises(ValueError, match="duplicadas"):
        pronosticar_serie(datos, "fecha", "ventas")


def test_no_supervisado_clusteriza_y_reporta_silhouette_finito() -> None:
    datos = pd.DataFrame(
        {
            "x": [0.0, 0.1, -0.1, 10.0, 10.1, 9.9, 20.0, 20.1, 19.9],
            "y": [0.0, -0.1, 0.1, 10.0, 9.9, 10.1, 20.0, 19.9, 20.1],
        }
    )
    resultado = agrupar_datos(datos)
    assert resultado.metricas["clusters"] in {2, 3, 4, 5}
    assert np.isfinite(resultado.metricas["silhouette"])


def test_optimizacion_busca_parametro_dentro_de_grid_limitado() -> None:
    resultado = optimizar_clasificador(datos_clasificacion(90), "etiqueta")
    assert resultado.metricas["mejor_alpha"] in {0.01, 0.1, 1.0, 10.0}
    assert resultado.metricas["evaluaciones"] == 4
    assert resultado.metricas["folds"] == 3


def test_evaluador_compara_baseline_y_dummy_con_metricas_validas() -> None:
    resultado = evaluar_baselines(datos_clasificacion(60), "etiqueta")
    assert "modelo_balanced_accuracy" in resultado.metricas
    assert "dummy_f1_macro" in resultado.metricas
    assert len(resultado.evidencias) == 4
    assert all(np.isfinite(valor) for valor in resultado.metricas.values() if isinstance(valor, float))


def test_evaluador_reporta_mae_positivo_para_regresion() -> None:
    datos = pd.DataFrame({"caracteristica": np.linspace(-2.0, 2.0, 60)})
    datos["objetivo"] = datos["caracteristica"] * 3.0 + 0.4

    resultado = evaluar_baselines(datos, "objetivo")

    assert resultado.metricas["modelo_mae"] >= 0
    assert resultado.metricas["dummy_mae"] >= 0
    assert "mae_negativo" not in resultado.metricas


def test_revisor_codigo_entrega_evidencia_de_mantenibilidad(tmp_path: Path) -> None:
    (tmp_path / "modulo.py").write_text("def publica(x):\n    return x + 1\n", encoding="utf-8")

    resultado = revisar_mantenibilidad(Configuracion(raiz=tmp_path))

    assert resultado.estado == EstadoResultado.COMPLETADO
    hallazgo = next(hallazgo for hallazgo in resultado.hallazgos if hallazgo.codigo == "REV_SIN_DOCSTRING_PUBLICA")
    assert hallazgo.evidencias[0].fuente == "modulo.py"
    assert hallazgo.evidencias[0].linea_inicio == 1
