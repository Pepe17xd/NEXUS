import json
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr

from nexus_ml_lab.llm import (
    ConfiguracionLLM,
    DefinicionFuncion,
    DefinicionHerramienta,
    ErrorAutenticacionLLM,
    ErrorConfiguracionLLM,
    ErrorHTTPModelo,
    ErrorRespuestaLLM,
    ErrorTiempoLLM,
    MensajeLLM,
    ProveedorNemotron,
)


def configuracion_llm(**cambios: object) -> ConfiguracionLLM:
    valores: dict[str, object] = {
        "proveedor": "nvidia",
        "api_key": SecretStr("clave-prueba-super-secreta"),
        "reintentos": 0,
    }
    valores.update(cambios)
    return ConfiguracionLLM.model_validate(valores)


def cliente_simulado(manejador) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(manejador))


def respuesta_chat(*, contenido: str = "respuesta", extras: dict | None = None) -> httpx.Response:
    datos = {
        "id": "respuesta-1",
        "model": "nvidia/nemotron-3-ultra-550b-a55b",
        "choices": [{"message": {"role": "assistant", "content": contenido}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 8, "completion_tokens": 3, "total_tokens": 11},
    }
    if extras:
        datos.update(extras)
    return httpx.Response(200, json=datos)


def test_configuracion_nvidia_lee_dotenv_privado_y_no_requiere_sdk(tmp_path: Path) -> None:
    archivo = tmp_path / ".env"
    archivo.write_text("NEXUS_LLM_PROVIDER=nvidia\nNVIDIA_API_KEY=clave-local\n", encoding="utf-8")
    archivo.chmod(0o600)

    configuracion = ConfiguracionLLM.desde_entorno(tmp_path, entorno={})

    assert configuracion.habilitado
    assert configuracion.api_key is not None
    assert configuracion.api_key.get_secret_value() == "clave-local"
    assert configuracion.modelo == "nvidia/nemotron-3-ultra-550b-a55b"


def test_configuracion_deshabilitada_no_consulta_ni_requiere_clave(tmp_path: Path) -> None:
    configuracion = ConfiguracionLLM.desde_entorno(tmp_path, entorno={})

    assert configuracion.habilitado is False
    with pytest.raises(ErrorConfiguracionLLM, match="NVIDIA_API_KEY"):
        ProveedorNemotron(configuracion)


def test_configuracion_rechaza_proveedor_sin_clave_y_dotenv_expuesto(tmp_path: Path) -> None:
    with pytest.raises(ErrorConfiguracionLLM, match="NVIDIA_API_KEY"):
        ConfiguracionLLM.desde_entorno(tmp_path, entorno={"NEXUS_LLM_PROVIDER": "nvidia"})

    archivo = tmp_path / ".env"
    archivo.write_text("NEXUS_LLM_PROVIDER=nvidia\nNVIDIA_API_KEY=clave\n", encoding="utf-8")
    archivo.chmod(0o644)
    with pytest.raises(ErrorConfiguracionLLM, match="0600"):
        ConfiguracionLLM.desde_entorno(tmp_path, entorno={})


def test_respuesta_correcta_normaliza_uso_y_tool_call_y_registra_solo_metadatos() -> None:
    eventos: list[dict[str, object]] = []
    datos = {
        "tool_calls": [
            {
                "id": "call-1",
                "type": "function",
                "function": {"name": "proponer_plan", "arguments": '{"tareas": []}'},
            }
        ]
    }

    def atender(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://integrate.api.nvidia.com/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer clave-prueba-super-secreta"
        cuerpo = json.loads(request.content)
        assert cuerpo["model"] == "nvidia/nemotron-3-ultra-550b-a55b"
        assert cuerpo["stream"] is False
        assert cuerpo["chat_template_kwargs"] == {
            "enable_thinking": True,
            "force_nonempty_content": True,
        }
        assert cuerpo["tools"][0]["function"]["name"] == "proponer_plan"
        return respuesta_chat(contenido="", extras={"choices": [{"message": {"role": "assistant", **datos}}]})

    cliente = cliente_simulado(atender)
    try:
        proveedor = ProveedorNemotron(configuracion_llm(), cliente_http=cliente, registrar=eventos.append)
        resultado = proveedor.completar(
            [MensajeLLM(role="system", content="Eres planificador."), MensajeLLM(role="user", content="Planifica.")],
            herramientas=[
                DefinicionHerramienta(
                    function=DefinicionFuncion(
                        name="proponer_plan",
                        description="Propone un plan validable.",
                        parameters={"type": "object", "properties": {"tareas": {"type": "array"}}},
                    )
                )
            ],
            tool_choice="required",
        )
    finally:
        cliente.close()

    assert resultado.llamadas_herramienta[0].nombre == "proponer_plan"
    assert resultado.llamadas_herramienta[0].argumentos == {"tareas": []}
    assert resultado.uso.total_tokens == 11
    assert eventos[0]["evento"] == "llm"
    assert "clave-prueba-super-secreta" not in str(eventos)
    assert "Planifica." not in str(eventos)


def test_error_401_no_expone_clave_ni_cuerpo_remoto() -> None:
    eventos: list[dict[str, object]] = []

    def atender(_: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="clave-prueba-super-secreta invalid")

    with cliente_simulado(atender) as cliente:
        proveedor = ProveedorNemotron(configuracion_llm(), cliente_http=cliente, registrar=eventos.append)
        with pytest.raises(ErrorAutenticacionLLM) as captura:
            proveedor.completar([MensajeLLM(role="user", content="hola")])

    assert "clave-prueba-super-secreta" not in str(captura.value)
    assert "invalid" not in str(captura.value)
    assert eventos[0]["estado"] == "autenticacion_rechazada"
    assert "clave-prueba-super-secreta" not in str(eventos)


def test_timeout_se_convierte_a_error_sanitizado_sin_reintento_ambiguo() -> None:
    def atender(_: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("detalle sensible")

    with cliente_simulado(atender) as cliente:
        proveedor = ProveedorNemotron(configuracion_llm(reintentos=2), cliente_http=cliente)
        with pytest.raises(ErrorTiempoLLM) as captura:
            proveedor.completar([MensajeLLM(role="user", content="hola")])

    assert "detalle sensible" not in str(captura.value)


def test_reintenta_error_temporal_una_vez_sin_reintentar_errores_de_cliente() -> None:
    llamadas = 0

    def atender(_: httpx.Request) -> httpx.Response:
        nonlocal llamadas
        llamadas += 1
        if llamadas == 1:
            return httpx.Response(503, text="temporal")
        return respuesta_chat()

    with cliente_simulado(atender) as cliente:
        proveedor = ProveedorNemotron(
            configuracion_llm(reintentos=1),
            cliente_http=cliente,
            pausa_reintento=lambda _: None,
        )
        resultado = proveedor.completar([MensajeLLM(role="user", content="hola")])
    assert llamadas == 2
    assert resultado.contenido == "respuesta"

    with cliente_simulado(lambda _: httpx.Response(422, text="no reintentar")) as cliente:
        proveedor = ProveedorNemotron(
            configuracion_llm(reintentos=2),
            cliente_http=cliente,
            pausa_reintento=lambda _: None,
        )
        with pytest.raises(ErrorHTTPModelo) as captura:
            proveedor.completar([MensajeLLM(role="user", content="hola")])
    assert captura.value.estado == 422


@pytest.mark.parametrize(
    "datos",
    [
        {"id": "x", "model": "m", "choices": []},
        {
            "id": "x",
            "model": "m",
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {"id": "c", "function": {"name": "f", "arguments": "no-json"}}
                        ]
                    }
                }
            ],
        },
    ],
)
def test_respuestas_malformadas_y_tool_calls_invalidas_se_rechazan(datos: dict) -> None:
    with cliente_simulado(lambda _: httpx.Response(200, json=datos)) as cliente:
        proveedor = ProveedorNemotron(configuracion_llm(), cliente_http=cliente)
        with pytest.raises(ErrorRespuestaLLM, match="malformada"):
            proveedor.completar([MensajeLLM(role="user", content="hola")])


def test_streaming_sse_emite_deltas_de_texto() -> None:
    contenido = (
        'data: {"choices":[{"delta":{"content":"hola "}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"NEXUS"}}]}\n\n'
        "data: [DONE]\n\n"
    )

    with cliente_simulado(
        lambda _: httpx.Response(200, text=contenido, headers={"content-type": "text/event-stream"})
    ) as cliente:
        proveedor = ProveedorNemotron(configuracion_llm(), cliente_http=cliente)
        fragmentos = list(proveedor.transmitir([MensajeLLM(role="user", content="hola")]))

    assert fragmentos == ["hola ", "NEXUS"]
