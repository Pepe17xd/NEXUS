import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nexus_ml_lab.agentes.ingeniero_ml.analisis_csv import TipoProblema, perfilar_csv, recomendar_problema
from nexus_ml_lab.cli import main


def _csv_binario(raiz: Path, *, filas: int = 160) -> tuple[Path, pd.DataFrame]:
    generador = np.random.default_rng(321)
    senal = generador.normal(size=filas)
    objetivo = (senal > 0).astype(int)
    datos = pd.DataFrame(
        {
            "senal": senal,
            "categoria": np.where(senal > 0, "norte", "sur"),
            "objetivo": objetivo,
            "copia_objetivo": objetivo,
            "identificador": np.arange(filas),
            "constante": "fijo",
        }
    )
    datos.loc[::13, "senal"] = np.nan
    ruta = raiz / "datos.csv"
    datos.to_csv(ruta, index=False)
    return ruta, datos


def _ejecutar(raiz: Path, *opciones: str) -> int:
    return main(
        [
            "laboratorio-csv",
            "--raiz",
            str(raiz),
            "--csv",
            "datos.csv",
            *opciones,
        ]
    )


def _reporte_reciente(raiz: Path) -> tuple[Path, dict]:
    experimentos = raiz / ".nexus_ml_lab" / "experimentos"
    carpeta = max(experimentos.iterdir(), key=lambda ruta: ruta.stat().st_mtime_ns)
    return carpeta, json.loads((carpeta / "informe_csv.json").read_text(encoding="utf-8"))


def _resultado_reciente(raiz: Path) -> dict:
    experimentos = raiz / ".nexus_ml_lab" / "experimentos"
    carpeta = max(experimentos.iterdir(), key=lambda ruta: ruta.stat().st_mtime_ns)
    return json.loads((carpeta / "resultado.json").read_text(encoding="utf-8"))


def test_perfilado_y_recomendacion_explicable_de_tareas() -> None:
    datos = pd.DataFrame(
        {
            "medida": [1.0, 2.0, 3.0, 1000.0, np.nan],
            "etiqueta_binaria": [0, 0, 1, 1, 1],
            "estado": ["a", "b", "b", "a", "a"],
        }
    )
    perfiles = {perfil.nombre: perfil for perfil in perfilar_csv(datos)}
    assert perfiles["medida"].valores_ausentes == 1
    assert perfiles["medida"].anomalías_iqr >= 1
    assert perfiles["medida"].posible_identificador is False
    assert recomendar_problema(datos, "etiqueta_binaria").tipo_sugerido == TipoProblema.CLASIFICACION_BINARIA

    multiclase = pd.DataFrame({"clase": ["a", "b", "c"] * 10})
    assert recomendar_problema(multiclase, "clase").tipo_confirmado == TipoProblema.CLASIFICACION_MULTICLASE
    regresion = pd.DataFrame({"valor": np.linspace(0.0, 100.0, 50)})
    assert recomendar_problema(regresion, "valor").tipo_sugerido == TipoProblema.REGRESION


def test_objetivo_numerico_ambiguo_exige_confirmacion(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    datos = pd.DataFrame({"senal": np.arange(60), "objetivo": np.arange(60) % 3})
    datos.to_csv(tmp_path / "datos.csv", index=False)
    assert _ejecutar(tmp_path, "--columna-objetivo", "objetivo", "--presupuesto-experimentos", "1") == 0
    capsys.readouterr()
    carpeta, reporte = _reporte_reciente(tmp_path)
    assert reporte["estado"] == "requiere_confirmacion"
    assert reporte["objetivo"]["confirmacion_requerida"] is True
    assert not (carpeta / "modelo.json").exists()
    assert (
        _ejecutar(
            tmp_path,
            "--columna-objetivo",
            "objetivo",
            "--confirmar-problema",
            "clasificacion_multiclase",
            "--presupuesto-experimentos",
            "1",
        )
        == 0
    )
    capsys.readouterr()
    _, reporte_confirmado = _reporte_reciente(tmp_path)
    assert reporte_confirmado["estado"] == "completado"
    assert reporte_confirmado["objetivo"]["tipo_confirmado"] == "clasificacion_multiclase"


def test_sin_columna_objetivo_solo_perfila_y_solicita_eleccion(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _csv_binario(tmp_path)
    assert _ejecutar(tmp_path, "--presupuesto-experimentos", "1") == 0
    capsys.readouterr()
    carpeta, reporte = _reporte_reciente(tmp_path)
    assert reporte["estado"] == "requiere_confirmacion"
    assert reporte["objetivo"]["columna_objetivo"] is None
    assert not (carpeta / "modelo.json").exists()
    assert set(reporte["auditorias"]) == {"bug_hunter", "adversarial_agent"}
    markdown = (carpeta / "informe_csv.md").read_text(encoding="utf-8")
    assert "## Objetivo y problema" in markdown
    assert "sin seleccionar" in markdown


def test_entrenamiento_binario_categorico_fuga_y_exportacion_privada(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ruta, _ = _csv_binario(tmp_path)
    contenido_original = ruta.read_bytes()
    hash_original = hashlib.sha256(contenido_original).hexdigest()

    codigo = _ejecutar(
        tmp_path,
        "--columna-objetivo",
        "objetivo",
        "--presupuesto-experimentos",
        "3",
        "--columna-grupo",
        "categoria",
        "--semilla",
        "77",
    )
    salida = capsys.readouterr()
    assert codigo == 0, salida.err
    carpeta, reporte = _reporte_reciente(tmp_path)
    assert reporte["estado"] == "completado"
    assert reporte["objetivo"]["tipo_confirmado"] == "clasificacion_binaria"
    assert reporte["modelo_seleccionado"]["nombre"]
    assert 0 <= reporte["metricas_holdout"]["accuracy"] <= 1
    assert 0 <= reporte["metricas_holdout"]["roc_auc"] <= 1
    assert 0 <= reporte["metricas_holdout"]["pr_auc_macro"] <= 1
    assert len(reporte["metricas_holdout"]["matriz_confusion"]) == 2
    assert "copia_objetivo" in reporte["preprocesamiento"]["columnas_fuga_excluidas_en_train"]
    assert "identificador" in reporte["preprocesamiento"]["columnas_identificadoras_excluidas"]
    assert "constante" in reporte["preprocesamiento"]["columnas_constantes_excluidas"]
    assert reporte["auditorias"]["bug_hunter"]["hallazgos"]
    assert reporte["auditorias"]["adversarial_agent"]["generalizacion"]["filas_prueba"] > 0
    assert reporte["auditorias"]["adversarial_agent"]["sensibilidad_valores_extremos"]["columnas_evaluadas"] > 0
    assert reporte["auditorias"]["adversarial_agent"]["metricas"]["brecha_observada"] > 0
    assert reporte["preprocesamiento"]["columna_grupo_excluida"] == "categoria"
    assert "auditorias_pendientes" not in reporte
    resultado = json.loads((carpeta / "resultado.json").read_text(encoding="utf-8"))
    assert {elemento["agente"] for elemento in resultado["resultados"]} == {
        "ingeniero_ml",
        "bug_hunter",
        "adversarial_agent",
    }
    assert resultado["procesamiento_externo"] is False
    markdown = (carpeta / "informe_csv.md").read_text(encoding="utf-8")
    assert "## Perfil de columnas" in markdown
    assert "## Métricas de holdout" in markdown
    assert "## Auditorías independientes" in markdown
    assert "## Conclusiones" in markdown
    modelo = json.loads((carpeta / "modelo.json").read_text(encoding="utf-8"))
    assert modelo["no_ejecutable"] is True
    assert modelo["preprocesamiento"]["transformadores"]
    assert (carpeta / "modelo.json").stat().st_mode & 0o777 == 0o600
    assert hashlib.sha256(ruta.read_bytes()).hexdigest() == hash_original


def test_multiclase_entrena_y_mide_auc_ovr(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    generador = np.random.default_rng(42)
    filas = 180
    clase = np.arange(filas) % 3
    datos = pd.DataFrame(
        {
            "x": clase + generador.normal(scale=0.15, size=filas),
            "y": generador.normal(size=filas),
            "objetivo": np.array(["rojo", "verde", "azul"])[clase],
        }
    )
    datos.to_csv(tmp_path / "datos.csv", index=False)
    codigo = _ejecutar(tmp_path, "--columna-objetivo", "objetivo", "--presupuesto-experimentos", "1")
    salida = capsys.readouterr()
    assert codigo == 0, salida.err
    _, reporte = _reporte_reciente(tmp_path)
    assert reporte["objetivo"]["tipo_confirmado"] == "clasificacion_multiclase"
    assert "roc_auc_ovr_macro" in reporte["metricas_holdout"]


def test_regresion_entrena_y_reporta_error_holdout(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    generador = np.random.default_rng(43)
    x = generador.normal(size=120)
    datos = pd.DataFrame({"senal": x, "categoria": np.where(x > 0, "a", "b"), "objetivo": 3 * x + 2})
    datos.to_csv(tmp_path / "datos.csv", index=False)
    codigo = _ejecutar(
        tmp_path,
        "--columna-objetivo",
        "objetivo",
        "--presupuesto-experimentos",
        "1",
    )
    salida = capsys.readouterr()
    assert codigo == 0, salida.err
    _, reporte = _reporte_reciente(tmp_path)
    assert reporte["objetivo"]["tipo_confirmado"] == "regresion"
    metricas = reporte["metricas_holdout"]
    assert metricas["mae"] >= 0
    assert metricas["mse"] >= 0
    assert metricas["rmse"] >= 0
    assert np.isfinite(metricas["r2"])


def test_presupuesto_habilita_candidatos_solo_en_dataset_acotado(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _csv_binario(tmp_path)
    codigo = _ejecutar(
        tmp_path,
        "--columna-objetivo",
        "objetivo",
        "--presupuesto-experimentos",
        "6",
    )
    salida = capsys.readouterr()
    assert codigo == 0, salida.err
    _, reporte = _reporte_reciente(tmp_path)
    nombres = {elemento["modelo"] for elemento in reporte["experimentos"]}
    assert {
        "Regresión logística",
        "Árbol de decisión",
        "Random Forest",
        "KNN",
        "Gradient Boosting",
        "MLP",
    }.issubset(nombres)
    assert all(elemento["estado"] == "completado" for elemento in reporte["experimentos"])


def test_dataset_pequeno_no_se_presenta_como_modelo_entrenado(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pd.DataFrame({"x": range(8), "objetivo": [0, 1] * 4}).to_csv(tmp_path / "datos.csv", index=False)
    codigo = _ejecutar(tmp_path, "--columna-objetivo", "objetivo", "--presupuesto-experimentos", "1")
    capsys.readouterr()
    assert codigo == 0
    carpeta, reporte = _reporte_reciente(tmp_path)
    assert reporte["estado"] == "datos_insuficientes"
    assert not (carpeta / "modelo.json").exists()


def test_clases_demasiado_escasas_se_rechazan(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    generador = np.random.default_rng(22)
    datos = pd.DataFrame({"x": generador.normal(size=32), "objetivo": [0] * 30 + [1, 1]})
    datos.to_csv(tmp_path / "datos.csv", index=False)
    codigo = _ejecutar(tmp_path, "--columna-objetivo", "objetivo", "--presupuesto-experimentos", "1")
    salida = capsys.readouterr()
    assert codigo == 0
    resultados = _resultado_reciente(tmp_path)["resultados"]
    error_modelado = next(resultado for resultado in resultados if resultado["agente"] == "ingeniero_ml")
    assert error_modelado["estado"] == "error"
    assert "tres ejemplos" in error_modelado["resumen"]
    assert "Informe verificado" in salida.out


def test_csv_invalido_y_ruta_externa_se_rechazan(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "datos.csv").write_text("objetivo,objetivo\n1,1\n", encoding="utf-8")
    codigo = _ejecutar(tmp_path, "--columna-objetivo", "objetivo")
    assert codigo == 0
    resultados = _resultado_reciente(tmp_path)["resultados"]
    error_modelado = next(resultado for resultado in resultados if resultado["agente"] == "ingeniero_ml")
    assert error_modelado["estado"] == "error"
    assert "nombres de columnas repetidos" in error_modelado["resumen"]
    capsys.readouterr()

    fuera = tmp_path.parent / f"{tmp_path.name}-fuera.csv"
    fuera.write_text("x,y\n1,0\n", encoding="utf-8")
    try:
        codigo = main(
            [
                "laboratorio-csv",
                "--raiz",
                str(tmp_path),
                "--csv",
                str(fuera),
                "--columna-objetivo",
                "y",
            ]
        )
        salida = capsys.readouterr()
        assert codigo == 0
        resultados = _resultado_reciente(tmp_path)["resultados"]
        error_modelado = next(resultado for resultado in resultados if resultado["agente"] == "ingeniero_ml")
        assert error_modelado["estado"] == "error"
        assert "permanecer" in error_modelado["resumen"]
        assert "Informe verificado" in salida.out
    finally:
        fuera.unlink(missing_ok=True)


def test_perfil_de_columnas_categoricas_y_constantes() -> None:
    datos = pd.DataFrame({"categoria": ["a", "b", None], "constante": [1, 1, 1]})
    perfiles = {perfil.nombre: perfil for perfil in perfilar_csv(datos)}
    assert perfiles["categoria"].tipo_detectado == "categórica"
    assert perfiles["categoria"].valores_ausentes == 1
    assert perfiles["constante"].es_constante


def test_filas_duplicadas_se_excluyen_solo_de_la_copia_de_trabajo(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    generador = np.random.default_rng(88)
    x = generador.normal(size=80)
    datos = pd.DataFrame({"x": x, "objetivo": (x > 0).astype(int)})
    datos = pd.concat([datos, datos.iloc[[0]]], ignore_index=True)
    datos.to_csv(tmp_path / "datos.csv", index=False)
    original = (tmp_path / "datos.csv").read_bytes()
    assert (
        _ejecutar(
            tmp_path,
            "--columna-objetivo",
            "objetivo",
            "--presupuesto-experimentos",
            "1",
        )
        == 0
    )
    capsys.readouterr()
    _, reporte = _reporte_reciente(tmp_path)
    assert reporte["conjunto_datos"]["duplicados"] == 1
    assert reporte["preprocesamiento"]["filas_duplicadas_excluidas"] == 1
    assert (tmp_path / "datos.csv").read_bytes() == original


@pytest.mark.parametrize("tipo_dependencia", ["temporal", "grupo"])
def test_dependencias_temporales_o_de_grupo_no_usan_holdout_aleatorio(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    tipo_dependencia: str,
) -> None:
    generador = np.random.default_rng(902)
    filas = 120
    datos = pd.DataFrame(
        {
            "senal": generador.normal(size=filas),
            "objetivo": np.tile([0, 1], filas // 2),
        }
    )
    if tipo_dependencia == "temporal":
        datos["fecha_registro"] = pd.date_range("2024-01-01", periods=filas, freq="D").astype(str)
    else:
        datos["usuario_id"] = np.repeat(np.arange(filas // 4), 4)
    datos.to_csv(tmp_path / "datos.csv", index=False)

    assert _ejecutar(tmp_path, "--columna-objetivo", "objetivo", "--presupuesto-experimentos", "1") == 0
    capsys.readouterr()
    carpeta, reporte = _reporte_reciente(tmp_path)

    assert reporte["estado"] == "requiere_particion_especial"
    assert reporte["particion_bloqueada"]
    assert not (carpeta / "modelo.joblib").exists()
    assert not (tmp_path / "resultados").exists()
