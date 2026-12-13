import json
import time
from pathlib import Path

import pytest

from nexus_ml_lab.configuracion import Configuracion
from nexus_ml_lab.seguridad import (
    AprobacionRequerida,
    Herramienta,
    Permiso,
    RegistroHerramientas,
    RegistroOperaciones,
    redactar_texto,
)


def test_rutas_se_confinan_y_bloquean_credenciales(tmp_path: Path) -> None:
    configuracion = Configuracion(raiz=tmp_path)
    interno = tmp_path / "doc.md"
    interno.write_text("datos", encoding="utf-8")
    secreto = tmp_path / ".env"
    secreto.write_text("TOKEN=secreto", encoding="utf-8")
    fuera = tmp_path.parent / "fuera.md"
    fuera.write_text("privado", encoding="utf-8")
    assert configuracion.ruta_confinada("doc.md") == interno
    with pytest.raises(PermissionError):
        configuracion.ruta_confinada(".env")
    with pytest.raises(PermissionError):
        configuracion.ruta_confinada(fuera)


def test_herramienta_exige_permiso_y_aprobacion_y_log_no_guarda_clave(tmp_path: Path) -> None:
    configuracion = Configuracion(raiz=tmp_path)
    registro_operaciones = RegistroOperaciones(configuracion)
    herramientas = RegistroHerramientas()
    herramientas.registrar(
        "investigador_cientifico",
        Herramienta(
            "accion_sensible",
            Permiso.LEER_DOCUMENTOS,
            lambda parametros: {"ok": True},
            requiere_aprobacion=True,
        ),
    )
    with pytest.raises(PermissionError):
        herramientas.invocar(
            "bug_hunter",
            "accion_sensible",
            {},
            limite_monotonic=time.monotonic() + 5,
            registro=registro_operaciones,
        )
    with pytest.raises(AprobacionRequerida):
        herramientas.invocar(
            "investigador_cientifico",
            "accion_sensible",
            {"token": "no-guardar-este-valor"},
            limite_monotonic=time.monotonic() + 5,
            registro=registro_operaciones,
        )
    resultado = herramientas.invocar(
        "investigador_cientifico",
        "accion_sensible",
        {},
        aprobaciones=frozenset({"accion_sensible"}),
        limite_monotonic=time.monotonic() + 5,
        registro=registro_operaciones,
    )
    assert resultado == {"ok": True}
    bitacora = (tmp_path / ".nexus_ml_lab" / "logs" / "operaciones.jsonl").read_text(encoding="utf-8")
    assert "no-guardar-este-valor" not in bitacora
    assert '"token"' not in bitacora


def test_redaccion_cubre_tokens_y_credenciales_en_url() -> None:
    contenido = (
        "api_key=valor AWS_SECRET_ACCESS_KEY=valor-aws "
        "https://usuario:clave@ejemplo.test github_pat_ABCDEFGHIJKLMNOPQRSTUVWXYZ123456"
    )
    resultado = redactar_texto(contenido)
    assert "valor" not in resultado
    assert "valor-aws" not in resultado
    assert "usuario:clave" not in resultado
    assert "ABCDEFGHIJKLMNOPQRSTUVWXYZ123456" not in resultado


def test_log_preserva_solo_contadores_de_uso_llm_no_sensibles(tmp_path: Path) -> None:
    configuracion = Configuracion(raiz=tmp_path)
    RegistroOperaciones(configuracion).registrar(
        {
            "evento": "llm",
            "id_ejecucion": "ejecucion-42",
            "prompt_tokens": 8,
            "completion_tokens": 3,
            "total_tokens": 11,
            "uso_modelo": {"entrada": 8, "salida": 3, "total": 11},
            "api_key": "secreto-que-no-debe-guardarse",
        }
    )
    linea = (tmp_path / ".nexus_ml_lab" / "logs" / "operaciones.jsonl").read_text(encoding="utf-8")
    evento = json.loads(linea)

    assert evento["id_ejecucion"] == "ejecucion-42"
    assert evento["uso_modelo"] == {"entrada": 8, "salida": 3, "total": 11}
    assert evento["prompt_tokens"] == "[REDACTADO]"
    assert evento["api_key"] == "[REDACTADO]"
    assert "secreto-que-no-debe-guardarse" not in linea
