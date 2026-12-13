"""Pruebas offline del diagnóstico aislado de planificación Nemotron."""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, ClassVar

import pytest

from nexus_ml_lab.agentes.ejecutor import Ejecutor
from nexus_ml_lab.diagnosticos import plan_nemotron
from nexus_ml_lab.llm.contratos import DefinicionHerramienta, MensajeLLM, RespuestaLLM

VALOR_PRIVADO_DE_PRUEBA = "fila-privada-7f19"


def _plan(extra: bool = False) -> dict[str, Any]:
    definiciones = [
        ("t1", "cientifico_datos", "interpretar_objetivo_csv", []),
        ("t2", "ingeniero_ml", "ejecutar_laboratorio_csv", ["t1"]),
        ("t3", "bug_hunter", "auditar_csv_laboratorio", ["t2"]),
        ("t4", "adversarial_agent", "auditar_modelo_csv", ["t2"]),
        ("t5", "evaluador_modelos", "auditar_modelo_entrenado_csv", ["t2"]),
        ("t6", "revisor_codigo", "revisar_codigo_reproducible_csv", ["t2"]),
    ]
    tareas = [
        {
            "id": id_tarea,
            "agente": agente,
            "herramienta": herramienta,
            "objetivo": f"Realizar la responsabilidad de {agente}.",
            "parametros": {},
            "dependencias": dependencias,
        }
        for id_tarea, agente, herramienta, dependencias in definiciones
    ]
    if extra:
        tareas.append(
            {
                "id": "extra",
                "agente": "bug_hunter",
                "herramienta": "auditar_codigo",
                "objetivo": "Intento de incluir una herramienta fuera de la allowlist.",
                "parametros": {},
                "dependencias": ["t2"],
            }
        )
    return {"tareas": tareas}


def _respuesta(extra: bool = False) -> RespuestaLLM:
    return RespuestaLLM.model_validate(
        {
            "id": "respuesta-offline",
            "modelo": "nemotron-mock-de-prueba",
            "uso": {"prompt_tokens": 21, "completion_tokens": 42, "total_tokens": 63},
            "llamadas_herramienta": [
                {
                    "id": "call-1",
                    "nombre": "proponer_plan",
                    "argumentos": _plan(extra),
                }
            ],
        }
    )


class ProveedorNemotronSimulado:
    """Proveedor testigo: registra una respuesta offline y nunca usa HTTP."""

    instancias: ClassVar[list[ProveedorNemotronSimulado]] = []
    respuesta: RespuestaLLM
    mensajes: list[MensajeLLM]
    registrar: Any

    def __init__(self, configuracion: Any, *, registrar: Any) -> None:
        self.registrar = registrar
        self.mensajes = []
        self.respuesta = _respuesta()
        self.instancias.append(self)

    def completar(
        self,
        mensajes: Sequence[MensajeLLM],
        *,
        herramientas: Sequence[DefinicionHerramienta] = (),
        tool_choice: str | dict[str, Any] | None = None,
    ) -> RespuestaLLM:
        self.mensajes = list(mensajes)
        self.registrar(
            {
                "evento": "llm",
                "proveedor": "nvidia",
                "modelo": "nvidia/nemotron-3-ultra-550b-a55b",
                "estado": "completada",
                "codigo_http": 200,
                "intentos_http": 1,
                "duracion_segundos": 0.01,
                "prompt_tokens": 21,
                "completion_tokens": 42,
                "total_tokens": 63,
                "llamadas_herramienta": 1,
            }
        )
        assert herramientas[0].function.name == "proponer_plan"
        assert tool_choice == {"type": "function", "function": {"name": "proponer_plan"}}
        return self.respuesta

    def transmitir(self, mensajes: Sequence[MensajeLLM]) -> Iterator[str]:
        yield ""

    def cerrar(self) -> None:
        return None

    def sanitizar_diagnostico(self, mensaje: str) -> str:
        return mensaje


@pytest.mark.parametrize("plan_invalido", [False, True])
def test_diagnostico_plan_guardado_sin_ejecutar_tareas(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    plan_invalido: bool,
) -> None:
    (tmp_path / "clientes.csv").write_text(
        f"referencia,ingresos,abandono\n{VALOR_PRIVADO_DE_PRUEBA},100,1\ncliente-b,200,0\n",
        encoding="utf-8",
    )
    (tmp_path / "objetivo.txt").write_text("Predecir abandono a partir del CSV.", encoding="utf-8")
    monkeypatch.setenv("NEXUS_LLM_PROVIDER", "nvidia")
    monkeypatch.setenv("NVIDIA_API_KEY", "clave-falsa-no-utilizada-en-red")

    proveedor = ProveedorNemotronSimulado

    def crear_proveedor(configuracion: Any, *, registrar: Any) -> ProveedorNemotronSimulado:
        instancia = proveedor(configuracion, registrar=registrar)
        instancia.respuesta = _respuesta(extra=plan_invalido)
        return instancia

    monkeypatch.setattr(plan_nemotron, "ProveedorNemotron", crear_proveedor)

    def no_ejecutar(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("La fase aislada no debe ejecutar herramientas.")

    monkeypatch.setattr(Ejecutor, "ejecutar", no_ejecutar)
    codigo, ruta, evidencia = plan_nemotron.ejecutar_diagnostico(
        raiz=tmp_path,
        csv="clientes.csv",
        instruccion="objetivo.txt",
    )

    almacenada = json.loads(ruta.read_text(encoding="utf-8"))
    assert almacenada == evidencia
    assert ruta.stat().st_mode & 0o777 == 0o600
    assert evidencia["solicitudes_http"] == 1
    assert evidencia["respuesta_http"][0]["codigo_http"] == 200
    assert evidencia["tokens"] == {"prompt_tokens": 21, "completion_tokens": 42, "total_tokens": 63}
    assert evidencia["tareas_ejecutadas"] == 0
    assert evidencia["agentes_ejecutados"] == 0
    assert evidencia["entrenamiento_ejecutado"] is False
    assert evidencia["catalogo_autorizado"] == [
        {"herramienta": herramienta, "agente": agente}
        for herramienta, agente in sorted(plan_nemotron._HERRAMIENTAS_CSV_ESPERADAS.items())
    ]
    assert VALOR_PRIVADO_DE_PRUEBA not in ruta.read_text(encoding="utf-8")
    assert "clave-falsa-no-utilizada-en-red" not in ruta.read_text(encoding="utf-8")
    assert "fila-privada" not in json.dumps(evidencia["metadatos_enviados"], ensure_ascii=False)
    mensajes_enviados = json.dumps(
        [mensaje.model_dump(mode="json") for mensaje in ProveedorNemotronSimulado.instancias[-1].mensajes],
        ensure_ascii=False,
    )
    assert VALOR_PRIVADO_DE_PRUEBA not in mensajes_enviados
    mensajes_modelo = ProveedorNemotronSimulado.instancias[-1].mensajes
    prefijo_catalogo = "Capacidades autorizadas: "
    contenido_sistema = mensajes_modelo[0].content or ""
    catalogo_serializado = contenido_sistema.split(prefijo_catalogo, maxsplit=1)[1]
    catalogo, _ = json.JSONDecoder().raw_decode(catalogo_serializado)
    assert {capacidad["herramienta"]: capacidad["agente"] for capacidad in catalogo} == (
        plan_nemotron._HERRAMIENTAS_CSV_ESPERADAS
    )
    contenido_usuario = json.loads(mensajes_modelo[1].content or "{}")
    assert set(contenido_usuario["metadatos_csv"]) == {"filas", "columnas"}
    assert all(
        set(columna)
        == {
            "nombre",
            "dtype",
            "tipo_detectado",
            "valores_distintos",
            "valores_ausentes",
            "porcentaje_ausente",
            "es_constante",
            "posible_identificador",
        }
        for columna in contenido_usuario["metadatos_csv"]["columnas"]
    )

    if plan_invalido:
        assert codigo != 0
        assert evidencia["validacion"]["aceptado"] is False
        assert evidencia["estado"] == "fallida"
        assert evidencia["fase"] == "validador_plan_local"
        assert evidencia["error"]["clase_original"] == "PermissionError"
        assert evidencia["error"]["traceback"]
        assert any(marco["archivo"] == "supervisor.py" for marco in evidencia["error"]["traceback"])
        assert evidencia["tool_calls"][0]["argumentos"]["tareas"][-1]["parametros"].startswith("omitidos")
    else:
        assert codigo == 0
        assert evidencia["validacion"]["aceptado"] is True
        assert evidencia["estado"] == "plan_aceptado_no_ejecutado"
        assert len(evidencia["plan_parseado"]) == 6

