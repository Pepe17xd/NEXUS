"""Pruebas integrales de la ruta autónoma CSV sin servicios externos."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from nexus_ml_lab.agentes.cientifico_datos.interpretacion_csv import inferir_objetivo_csv
from nexus_ml_lab.agentes.ingeniero_ml.entrega_csv import verificar_manifiesto_sha256
from nexus_ml_lab.cli import main
from nexus_ml_lab.llm.contratos import DefinicionHerramienta, MensajeLLM, RespuestaLLM


def test_inferencia_objetivo_es_explicable_y_se_detiene_si_es_ambigua() -> None:
    generador = np.random.default_rng(112)
    señal = generador.normal(size=100)
    datos = pd.DataFrame(
        {
            "horas_practica": señal,
            "resultado_previo": señal * 2,
            "resultado_final": señal * 3 + generador.normal(scale=0.1, size=100),
        }
    )

    decision = inferir_objetivo_csv(datos, "Predecir el resultado final del proceso")
    ambigua = inferir_objetivo_csv(datos, "Quiero aprender patrones útiles de estos datos")

    assert decision.columna_objetivo == "resultado_final"
    assert decision.tipo_problema == "regresion"
    assert decision.confianza_lexica == 1.0
    assert "resultado_previo" in str(decision.candidatos)
    assert ambigua.ambiguo is True
    assert ambigua.columna_objetivo is None


def test_decision_nemotron_recibe_metadatos_sin_filas_y_rechaza_columna_inventada() -> None:
    from nexus_ml_lab.agentes.cientifico_datos.interpretacion_csv import interpretar_objetivo_nemotron

    class ProveedorFalso:
        def __init__(self, argumentos: dict[str, object]) -> None:
            self.argumentos = argumentos
            self.mensajes: list[MensajeLLM] = []

        def completar(
            self,
            mensajes: list[MensajeLLM],
            *,
            herramientas: list[DefinicionHerramienta],
            tool_choice: str | dict[str, object],
        ) -> RespuestaLLM:
            self.mensajes = mensajes
            assert herramientas[0].function.name == "proponer_objetivo_csv"
            assert tool_choice == {"type": "function", "function": {"name": "proponer_objetivo_csv"}}
            return RespuestaLLM.model_validate(
                {
                    "id": "respuesta-local-prueba",
                    "modelo": "nemotron-mock",
                    "llamadas_herramienta": [
                        {"id": "decision-1", "nombre": "proponer_objetivo_csv", "argumentos": self.argumentos}
                    ],
                }
            )

    datos = pd.DataFrame(
        {
            "nombre": ["ESTUDIANTE-PRIVADO-01", "ESTUDIANTE-PRIVADO-02", "ESTUDIANTE-PRIVADO-03"],
            "nota_final": [12.0, 15.0, 18.0],
        }
    )
    respuesta_correcta = ProveedorFalso(
        {
            "columna_objetivo": "nota_final",
            "tipo_problema": "regresion",
            "confianza": 0.95,
            "razon": "La instrucción nombra la medida numérica final.",
        }
    )

    decision = interpretar_objetivo_nemotron(respuesta_correcta, datos, "Predecir la nota final")
    prompt_enviado = " ".join(mensaje.content or "" for mensaje in respuesta_correcta.mensajes)
    respuesta_invalida = ProveedorFalso(
        {
            "columna_objetivo": "objetivo_inventado",
            "tipo_problema": "regresion",
            "confianza": 0.99,
            "razon": "La columna propuesta no forma parte del perfil.",
        }
    )
    decision_invalida = interpretar_objetivo_nemotron(respuesta_invalida, datos, "Predecir la nota final")

    assert decision.columna_objetivo == "nota_final"
    assert decision.fuente_decision == "nemotron"
    assert decision.tipo_problema == "regresion"
    assert "ESTUDIANTE-PRIVADO" not in prompt_enviado
    assert "nota_final" in prompt_enviado
    assert decision_invalida.ambiguo is True
    assert decision_invalida.columna_objetivo is None


def _crear_proyecto(raiz: Path) -> None:
    generador = np.random.default_rng(207)
    filas = 180
    horas = generador.uniform(1.0, 10.0, size=filas)
    nota_previa = generador.uniform(5.0, 19.0, size=filas)
    etiqueta = generador.choice(["mañana", "tarde"], size=filas)
    ajuste = np.where(etiqueta == "mañana", 0.4, -0.3)
    objetivo = 1.15 * horas + 0.38 * nota_previa + ajuste + generador.normal(scale=0.7, size=filas)
    datos = pd.DataFrame(
        {
            "horas_practica": horas,
            "nota_previa": nota_previa,
            "turno": etiqueta,
            "calificacion_final": objetivo,
        }
    )
    datos.loc[::19, "horas_practica"] = np.nan
    datos.to_csv(raiz / "datos.csv", index=False)
    (raiz / "objetivo.txt").write_text(
        "Quiero predecir la calificación final con la información disponible y justificar la selección.",
        encoding="utf-8",
    )


def test_proyecto_csv_ejecuta_agentes_audita_y_publica_reproduccion(tmp_path: Path, capsys) -> None:
    _crear_proyecto(tmp_path)
    codigo = main(
        [
            "proyecto-csv",
            "--raiz",
            str(tmp_path),
            "--csv",
            "datos.csv",
            "--instruccion",
            "objetivo.txt",
            "--presupuesto-experimentos",
            "3",
        ]
    )
    salida = capsys.readouterr()
    assert codigo == 0, salida.err
    ejecuciones = list((tmp_path / ".nexus_ml_lab" / "experimentos").iterdir())
    resultado = json.loads((ejecuciones[0] / "resultado.json").read_text(encoding="utf-8"))
    agentes = {elemento["agente"] for elemento in resultado["resultados"]}
    assert agentes == {
        "cientifico_datos",
        "ingeniero_ml",
        "bug_hunter",
        "adversarial_agent",
        "evaluador_modelos",
        "revisor_codigo",
    }
    assert resultado["verificacion"]["resultados_validos"] == 6
    assert resultado["verificacion"]["concurrencia_maxima"] == 2
    assert resultado["procesamiento_externo"] is False

    carpeta_resultados = next((tmp_path / "resultados").iterdir())
    esperados = {
        "modelo.joblib",
        "modelo.json",
        "reproducir.py",
        "requirements.txt",
        "informe_csv.md",
        "informe_csv.json",
        "auditoria.json",
        "decisiones_agentes.json",
        "configuracion_experimento.json",
        "tiempos_ejecucion.json",
        "comparacion_modelos.png",
        "README_resultados.md",
        "manifiesto_sha256.json",
    }
    assert esperados.issubset({ruta.name for ruta in carpeta_resultados.iterdir()})
    reporte = json.loads((carpeta_resultados / "informe_csv.json").read_text(encoding="utf-8"))
    assert reporte["decision_supervisor"]["columna_objetivo"] == "calificacion_final"
    assert reporte["objetivo"]["tipo_confirmado"] == "regresion"
    assert reporte["evaluacion_independiente"] == "aprobada"
    assert reporte["auditorias"]["revisor_codigo"]["estado"] == "aprobado"
    auditoria_evaluador = reporte["auditorias"]["evaluador_modelos"]
    assert auditoria_evaluador["estado"] == "aprobado"
    assert auditoria_evaluador["validacion_ajuste_train"] is True
    assert auditoria_evaluador["metadatos_reproduccion_coinciden"] is True
    assert auditoria_evaluador["evaluacion_seleccion_cv"]["ganador_recalculado"] == (
        reporte["modelo_seleccionado"]["nombre"]
    )
    assert (carpeta_resultados / "modelo.joblib").stat().st_mode & 0o777 == 0o600
    assert reporte["configuracion_experimento"]["versiones"]["scikit_learn"] in (
        carpeta_resultados / "requirements.txt"
    ).read_text(encoding="utf-8")
    assert verificar_manifiesto_sha256(carpeta_resultados)["valido"] is True
    tiempos = json.loads((carpeta_resultados / "tiempos_ejecucion.json").read_text(encoding="utf-8"))
    assert tiempos["concurrencia_maxima_observada"] == 2
    assert tiempos["concurrencia_configurada"] == 2
    assert tiempos["memoria_dataframe_bytes"] > 0
    assert tiempos["rss_pico_proceso_mb"] > 0
    assert tiempos["modelos"]

    # El script proviene de una plantilla fija, pasa revisión AST y solo lee el CSV confinado.
    entorno = {"PATH": os.environ.get("PATH", ""), "PYTHONIOENCODING": "utf-8"}
    reproduccion = subprocess.run(
        [sys.executable, "-I", str(carpeta_resultados / "reproducir.py"), "--csv", str(tmp_path / "datos.csv")],
        cwd=tmp_path,
        env=entorno,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert reproduccion.returncode == 0, reproduccion.stderr
    metricas_reproducidas = json.loads(reproduccion.stdout)
    assert metricas_reproducidas["modelo_seleccionado"] == reporte["modelo_seleccionado"]["nombre"]
    for metrica in ("mae", "mse", "rmse", "r2"):
        assert np.isclose(
            metricas_reproducidas["metricas_holdout"][metrica], reporte["metricas_holdout"][metrica], atol=1e-10
        )


def test_regresion_no_lineal_con_nulos_extremos_y_fuga_se_audita_independientemente(
    tmp_path: Path,
    capsys,
) -> None:
    generador = np.random.default_rng(610)
    filas = 150
    x = generador.uniform(-3, 3, size=filas)
    respuesta = 1.8 * x**2 - 0.4 * x + generador.normal(scale=0.3, size=filas)
    x[::23] = np.nan
    x[0] = 25.0
    datos = pd.DataFrame({"senal": x, "copia_respuesta": respuesta, "respuesta": respuesta})
    datos.to_csv(tmp_path / "datos.csv", index=False)
    (tmp_path / "objetivo.txt").write_text("Predecir la respuesta continua.", encoding="utf-8")

    codigo = main(
        [
            "proyecto-csv",
            "--raiz",
            str(tmp_path),
            "--csv",
            "datos.csv",
            "--instruccion",
            "objetivo.txt",
            "--columna-objetivo",
            "respuesta",
            "--presupuesto-experimentos",
            "3",
        ]
    )
    salida = capsys.readouterr()
    assert codigo == 0, salida.err
    carpeta = next((tmp_path / "resultados").iterdir())
    reporte = json.loads((carpeta / "informe_csv.json").read_text(encoding="utf-8"))
    assert reporte["objetivo"]["tipo_confirmado"] == "regresion"
    assert "copia_respuesta" in reporte["preprocesamiento"]["columnas_fuga_excluidas_en_train"]
    adversarial = reporte["auditorias"]["adversarial_agent"]
    assert adversarial["robustez_perturbacion"]["tipo_perturbacion"] == "ruido_gaussiano_aditivo"
    assert adversarial["sensibilidad_valores_extremos"]["tipo_perturbacion"] == "inyeccion_univariada_valores_extremos"
    assert adversarial["sensibilidad_valores_extremos"]["resultados_por_columna"]
    assert reporte["auditorias"]["evaluador_modelos"]["estado"] == "aprobado"
    assert verificar_manifiesto_sha256(carpeta)["valido"] is True


def test_clasificacion_desbalanceada_con_nulos_y_fuga_se_evalua_con_f1_macro(
    tmp_path: Path,
    capsys,
) -> None:
    generador = np.random.default_rng(611)
    filas = 180
    aprobado = np.array([0] * 162 + [1] * 18)
    generador.shuffle(aprobado)
    senal = aprobado * 2.2 + generador.normal(scale=1.0, size=filas)
    tipo = np.where(np.arange(filas) % 2 == 0, "diurno", "nocturno").astype(object)
    senal[::29] = np.nan
    tipo[::31] = None
    senal[2] = 30.0
    datos = pd.DataFrame({"senal": senal, "turno": tipo, "copia_aprobado": aprobado, "aprobado": aprobado})
    datos.to_csv(tmp_path / "datos.csv", index=False)
    (tmp_path / "objetivo.txt").write_text("Predecir si el estudiante será aprobado.", encoding="utf-8")

    codigo = main(
        [
            "proyecto-csv",
            "--raiz",
            str(tmp_path),
            "--csv",
            "datos.csv",
            "--instruccion",
            "objetivo.txt",
            "--columna-objetivo",
            "aprobado",
            "--presupuesto-experimentos",
            "1",
        ]
    )
    salida = capsys.readouterr()
    assert codigo == 0, salida.err
    carpeta = next((tmp_path / "resultados").iterdir())
    reporte = json.loads((carpeta / "informe_csv.json").read_text(encoding="utf-8"))
    assert reporte["objetivo"]["tipo_confirmado"] == "clasificacion_binaria"
    assert "copia_aprobado" in reporte["preprocesamiento"]["columnas_fuga_excluidas_en_train"]
    assert reporte["auditorias"]["evaluador_modelos"]["estado"] == "aprobado"
    adversarial = reporte["auditorias"]["adversarial_agent"]
    assert adversarial["robustez_perturbacion"]["metrica_score"] == "f1_macro"
    assert adversarial["robustez_perturbacion"]["score_base"] is not None
    assert adversarial["sensibilidad_valores_extremos"]["resultados_por_columna"]
    assert verificar_manifiesto_sha256(carpeta)["valido"] is True
    entorno = {"PATH": os.environ.get("PATH", ""), "PYTHONIOENCODING": "utf-8"}
    reproduccion = subprocess.run(
        [sys.executable, "-I", str(carpeta / "reproducir.py"), "--csv", str(tmp_path / "datos.csv")],
        cwd=tmp_path,
        env=entorno,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert reproduccion.returncode == 0, reproduccion.stderr
    resultados_reproducidos = json.loads(reproduccion.stdout)
    assert resultados_reproducidos["modelo_seleccionado"] == reporte["modelo_seleccionado"]["nombre"]
    assert np.isclose(
        resultados_reproducidos["metricas_holdout"]["f1_macro"],
        reporte["metricas_holdout"]["f1_macro"],
        atol=1e-10,
    )


def test_clasificacion_multiclase_recalcula_cv_holdout_y_auc_ovr(tmp_path: Path, capsys) -> None:
    generador = np.random.default_rng(612)
    filas = 180
    clase = np.arange(filas) % 3
    datos = pd.DataFrame(
        {
            "senal": clase + generador.normal(scale=0.2, size=filas),
            "ruido": generador.normal(size=filas),
            "grupo": np.array(["a", "b", "c"])[clase],
            "resultado": np.array(["rojo", "verde", "azul"])[clase],
        }
    )
    datos.to_csv(tmp_path / "datos.csv", index=False)
    (tmp_path / "objetivo.txt").write_text("Predecir el resultado categórico.", encoding="utf-8")

    codigo = main(
        [
            "proyecto-csv",
            "--raiz",
            str(tmp_path),
            "--csv",
            "datos.csv",
            "--instruccion",
            "objetivo.txt",
            "--columna-objetivo",
            "resultado",
            "--presupuesto-experimentos",
            "1",
        ]
    )
    salida = capsys.readouterr()
    assert codigo == 0, salida.err
    carpeta = next((tmp_path / "resultados").iterdir())
    reporte = json.loads((carpeta / "informe_csv.json").read_text(encoding="utf-8"))
    assert reporte["objetivo"]["tipo_confirmado"] == "clasificacion_multiclase"
    assert "roc_auc_ovr_macro" in reporte["metricas_holdout"]
    assert reporte["auditorias"]["evaluador_modelos"]["estado"] == "aprobado"
    assert reporte["auditorias"]["evaluador_modelos"]["evaluacion_seleccion_cv"]["métrica"] == "f1_macro"
    assert verificar_manifiesto_sha256(carpeta)["valido"] is True


def test_proyecto_csv_ambiguo_no_entrena_ni_publica(tmp_path: Path, capsys) -> None:
    generador = np.random.default_rng(4)
    pd.DataFrame(
        {"indicador_a": generador.normal(size=60), "indicador_b": generador.normal(size=60)}
    ).to_csv(tmp_path / "datos.csv", index=False)
    (tmp_path / "objetivo.txt").write_text("Quiero aprender patrones útiles de estos datos.", encoding="utf-8")

    codigo = main(
        [
            "proyecto-csv",
            "--raiz",
            str(tmp_path),
            "--csv",
            "datos.csv",
            "--instruccion",
            "objetivo.txt",
        ]
    )
    salida = capsys.readouterr()

    assert codigo == 0, salida.err
    assert not (tmp_path / "resultados").exists()
    ejecucion = next((tmp_path / ".nexus_ml_lab" / "experimentos").iterdir())
    informe = json.loads((ejecucion / "resultado.json").read_text(encoding="utf-8"))
    assert len(informe["tareas"]) == 6
    assert all(not resultado["estado"] == "completado" for resultado in informe["resultados"])
    assert any("suficiente certeza" in resultado["resumen"] for resultado in informe["resultados"])
