import os
from pathlib import Path

import pytest

from nexus_ml_lab.llm import (
    ConfiguracionLLM,
    DefinicionFuncion,
    DefinicionHerramienta,
    MensajeLLM,
    ProveedorNemotron,
)

pytestmark = pytest.mark.nvidia


def _prueba_nvidia_habilitada() -> bool:
    if os.environ.get("NEXUS_EJECUTAR_PRUEBAS_NVIDIA") != "1":
        return False
    try:
        configuracion = ConfiguracionLLM.desde_entorno(Path.cwd())
    except (OSError, ValueError):
        return False
    return configuracion.habilitado and configuracion.api_key is not None


@pytest.mark.skipif(
    not _prueba_nvidia_habilitada(),
    reason="requiere NVIDIA_API_KEY desde .env/entorno y autorización NEXUS_EJECUTAR_PRUEBAS_NVIDIA=1",
)
def test_nvidia_devuelve_tool_call_estructurado() -> None:
    configuracion = ConfiguracionLLM.desde_entorno(Path.cwd()).model_copy(update={"max_tokens": 128})
    herramienta = DefinicionHerramienta(
        function=DefinicionFuncion(
            name="confirmar_prueba",
            description="Devuelve el estado de la prueba solicitada.",
            parameters={
                "type": "object",
                "properties": {"estado": {"type": "string", "enum": ["ok"]}},
                "required": ["estado"],
                "additionalProperties": False,
            },
        )
    )
    with ProveedorNemotron(configuracion) as proveedor:
        respuesta = proveedor.completar(
            [
                MensajeLLM(role="system", content="Llama la herramienta pedida. No respondas con texto libre."),
                MensajeLLM(role="user", content="Confirma la prueba usando estado ok."),
            ],
            herramientas=[herramienta],
            tool_choice={"type": "function", "function": {"name": "confirmar_prueba"}},
        )

    assert respuesta.modelo == configuracion.modelo
    assert len(respuesta.llamadas_herramienta) == 1
    assert respuesta.llamadas_herramienta[0].nombre == "confirmar_prueba"
    assert respuesta.llamadas_herramienta[0].argumentos == {"estado": "ok"}
