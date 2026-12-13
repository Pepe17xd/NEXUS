import json
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from nexus_ml_lab.agentes.cientifico_datos.interpretacion_csv import interpretar_objetivo_nemotron
from nexus_ml_lab.agentes.ejecutor import Ejecutor
from nexus_ml_lab.agentes.orquestador import NexusMLLab
from nexus_ml_lab.agentes.planificador.supervisor import PlanificadorNemotron
from nexus_ml_lab.configuracion import Configuracion
from nexus_ml_lab.llm.contratos import DefinicionHerramienta, MensajeLLM, RespuestaLLM
from nexus_ml_lab.modelos import EstadoResultado, ResultadoAgente, Solicitud, Tarea
from nexus_ml_lab.seguridad import RegistroOperaciones


class ProveedorFalso:
    def __init__(self, *respuestas: RespuestaLLM) -> None:
        self.respuestas = list(respuestas)
        self.llamadas: list[dict[str, Any]] = []

    def completar(
        self,
        mensajes: Sequence[MensajeLLM],
        *,
        herramientas: Sequence[DefinicionHerramienta] = (),
        tool_choice: str | dict[str, Any] | None = None,
    ) -> RespuestaLLM:
        self.llamadas.append(
            {
                "mensajes": mensajes,
                "herramientas": herramientas,
                "tool_choice": tool_choice,
            }
        )
        return self.respuestas.pop(0)

    def transmitir(self, mensajes: Sequence[MensajeLLM]) -> Iterator[str]:
        yield ""


def respuesta_herramienta(nombre: str, argumentos: dict[str, Any]) -> RespuestaLLM:
    return RespuestaLLM.model_validate(
        {
            "id": "respuesta-prueba",
            "modelo": "nemotron-prueba",
            "llamadas_herramienta": [
                {"id": "llamada-1", "nombre": nombre, "argumentos": argumentos}
            ],
        }
    )


def crear_supervisor(tmp_path: Path, proveedor: ProveedorFalso, max_tareas: int = 8) -> PlanificadorNemotron:
    configuracion = Configuracion(raiz=tmp_path, max_tareas=max_tareas)
    ejecutor = Ejecutor(configuracion, RegistroOperaciones(configuracion))
    return PlanificadorNemotron(proveedor, ejecutor, max_tareas)


def test_planifica_solo_herramienta_registrada_y_valida_dependencias(tmp_path: Path) -> None:
    proveedor = ProveedorFalso(
        respuesta_herramienta(
            "proponer_plan",
            {
                "tareas": [
                    {
                        "id": "auditoria",
                        "agente": "bug_hunter",
                        "herramienta": "auditar_codigo",
                        "objetivo": "Auditar el código del proyecto.",
                        "parametros": {},
                        "dependencias": [],
                    },
                    {
                        "id": "otra-auditoria",
                        "agente": "bug_hunter",
                        "herramienta": "auditar_codigo",
                        "objetivo": "Revisar nuevamente el código.",
                        "parametros": {},
                        "dependencias": ["auditoria"],
                    },
                ]
            },
        )
    )
    supervisor = crear_supervisor(tmp_path, proveedor)

    tareas, mensajes = supervisor.planificar(Solicitud(objetivo="Audita el código de este proyecto"))

    assert [tarea.id for tarea in tareas] == ["auditoria", "otra-auditoria"]
    assert tareas[1].dependencias == ["auditoria"]
    assert "validado contra el registro" in mensajes[0]
    peticion = proveedor.llamadas[0]
    assert peticion["tool_choice"] == {"type": "function", "function": {"name": "proponer_plan"}}
    assert "auditar_codigo" in str(peticion["mensajes"][0].content)


def test_interpretacion_nemotron_solo_recibe_perfil_y_frecuencias_agregadas() -> None:
    datos = pd.DataFrame(
        {
            "abandono": [1, 1, 1, 0],
            "tipo": ["cliente_privado_a", "cliente_privado_b", "cliente_privado_c", "cliente_privado_d"],
            "promocion_activa": [0, 0, 0, 1],
        }
    )
    proveedor = ProveedorFalso(
        respuesta_herramienta(
            "proponer_objetivo_csv",
            {
                "columna_objetivo": "abandono",
                "tipo_problema": "clasificacion_binaria",
                "confianza": 0.99,
                "razon": "La instrucción nombra abandono y el perfil confirma dos clases.",
            },
        )
    )

    decision = interpretar_objetivo_nemotron(proveedor, datos, "Predecir el abandono de clientes")

    mensaje_usuario = proveedor.llamadas[0]["mensajes"][1].content
    assert mensaje_usuario is not None
    contexto = json.loads(mensaje_usuario)
    assert contexto["frecuencias_clases_binarias"]["abandono"] == [3, 1]
    assert contexto["frecuencias_clases_binarias"]["promocion_activa"] == [3, 1]
    assert decision.columna_objetivo == "abandono"
    assert decision.tipo_problema == "clasificacion_binaria"
    assert all(
        valor not in mensaje_usuario
        for valor in ("cliente_privado_a", "cliente_privado_b", "cliente_privado_c", "cliente_privado_d")
    )


def test_planifica_con_aliases_y_no_envia_rutas_ni_columnas_reales(tmp_path: Path) -> None:
    proveedor = ProveedorFalso(
        respuesta_herramienta(
            "proponer_plan",
            {
                "tareas": [
                    {
                        "id": "mlp",
                        "agente": "especialista_deep_learning",
                        "herramienta": "entrenar_mlp_tabular",
                        "objetivo": "Evalúa un MLP tabular.",
                        "parametros": {
                            "csv": "CSV_USUARIO",
                            "columna_objetivo": "COLUMNA_OBJETIVO",
                        },
                        "dependencias": [],
                    }
                ]
            },
        )
    )
    supervisor = crear_supervisor(tmp_path, proveedor)
    solicitud = Solicitud(
        objetivo="Entrena un MLP",
        csv="datos/etiquetas_confidenciales.csv",
        columna_objetivo="diagnostico_privado",
    )

    tareas, _ = supervisor.planificar(solicitud)

    prompt = str(proveedor.llamadas[0]["mensajes"])
    assert tareas[0].parametros == {
        "csv": "datos/etiquetas_confidenciales.csv",
        "columna_objetivo": "diagnostico_privado",
    }
    assert "CSV_USUARIO" in prompt
    assert "COLUMNA_OBJETIVO" in prompt
    assert "etiquetas_confidenciales.csv" not in prompt
    assert "diagnostico_privado" not in prompt


def test_plan_csv_autonomo_filtra_capacidades_y_fija_parametros_fuera_del_llm(tmp_path: Path) -> None:
    definiciones = [
        ("interpretar", "cientifico_datos", "interpretar_objetivo_csv", [], {
            "csv": "/etc/passwd", "objetivo": "inventado", "columna_objetivo": "abandono",
            "confirmar_problema": None,
        }),
        ("entrenar", "ingeniero_ml", "ejecutar_laboratorio_csv", ["interpretar"], {
            "csv": "/etc/passwd", "columna_objetivo": "inventado", "presupuesto_experimentos": 24,
            "semilla": 9,
        }),
        ("bug", "bug_hunter", "auditar_csv_laboratorio", ["entrenar"], {"csv": "/etc/passwd"}),
        ("adversarial", "adversarial_agent", "auditar_modelo_csv", ["entrenar"], {"csv": "/etc/passwd"}),
        ("evaluar", "evaluador_modelos", "auditar_modelo_entrenado_csv", ["entrenar"], {}),
        ("revisar", "revisor_codigo", "revisar_codigo_reproducible_csv", ["entrenar"], {}),
    ]
    proveedor = ProveedorFalso(
        respuesta_herramienta(
            "proponer_plan",
            {
                "tareas": [
                    {
                        "id": identificador,
                        "agente": agente,
                        "herramienta": herramienta,
                        "objetivo": f"Ejecuta {herramienta}.",
                        "parametros": parametros,
                        "dependencias": dependencias,
                    }
                    for identificador, agente, herramienta, dependencias, parametros in definiciones
                ]
            },
        )
    )
    supervisor = crear_supervisor(tmp_path, proveedor)
    solicitud = Solicitud(
        objetivo="Predecir el abandono de clientes",
        modo_autonomo=True,
        csv="clientes.csv",
        presupuesto_experimentos=5,
        semilla=42,
    )

    tareas, _ = supervisor.planificar(solicitud)

    por_herramienta = {tarea.herramienta: tarea for tarea in tareas}
    assert por_herramienta["interpretar_objetivo_csv"].parametros == {
        "csv": "clientes.csv",
        "objetivo": solicitud.objetivo,
        "columna_objetivo": None,
        "confirmar_problema": None,
    }
    assert por_herramienta["ejecutar_laboratorio_csv"].parametros["presupuesto_experimentos"] == 5
    assert por_herramienta["ejecutar_laboratorio_csv"].parametros["semilla"] == 42
    assert all(tarea.parametros.get("csv") in (None, "clientes.csv") for tarea in tareas)
    prompt = str(proveedor.llamadas[0]["mensajes"][0].content)
    assert "exactamente una tarea" in prompt
    assert "No propongas parámetros" in prompt
    assert "perfilar_datos" not in prompt
    assert "auditar_codigo" not in prompt


def test_plan_csv_autonomo_sigue_rechazando_capacidades_fuera_del_flujo(tmp_path: Path) -> None:
    proveedor = ProveedorFalso(
        respuesta_herramienta(
            "proponer_plan",
            {
                "tareas": [
                    {
                        "id": "perfil-extra",
                        "agente": "cientifico_datos",
                        "herramienta": "perfilar_datos",
                        "objetivo": "Añade una tarea fuera del plan CSV cerrado.",
                        "parametros": {"csv": "CSV_USUARIO"},
                        "dependencias": [],
                    }
                ]
            },
        )
    )
    supervisor = crear_supervisor(tmp_path, proveedor)

    with pytest.raises(PermissionError, match="fuera del flujo aprobado"):
        supervisor.planificar(
            Solicitud(objetivo="Predecir abandono", modo_autonomo=True, csv="clientes.csv")
        )


@pytest.mark.parametrize(
    "tareas",
    [
        [
            {
                "id": "x",
                "agente": "bug_hunter",
                "herramienta": "herramienta_inventada",
                "objetivo": "Ejecutar una orden.",
                "parametros": {},
                "dependencias": [],
            }
        ],
        [
            {
                "id": "x",
                "agente": "investigador_cientifico",
                "herramienta": "auditar_codigo",
                "objetivo": "Cruzar agentes y capacidades.",
                "parametros": {},
                "dependencias": [],
            }
        ],
        [
            {
                "id": "x",
                "agente": "bug_hunter",
                "herramienta": "auditar_codigo",
                "objetivo": "Auditar código.",
                "parametros": {"comando": "rm -rf /"},
                "dependencias": [],
            }
        ],
    ],
)
def test_rechaza_herramientas_agentes_o_parametros_no_permitidos(tmp_path: Path, tareas: list[dict[str, Any]]) -> None:
    supervisor = crear_supervisor(tmp_path, ProveedorFalso(respuesta_herramienta("proponer_plan", {"tareas": tareas})))

    with pytest.raises((PermissionError, ValueError)):
        supervisor.planificar(Solicitud(objetivo="Analiza el proyecto"))


def test_rechaza_dependencias_desconocidas_y_rutas_no_autorizadas(tmp_path: Path) -> None:
    dependencia_invalida = {
        "id": "x",
        "agente": "investigador_cientifico",
        "herramienta": "investigar_documentos",
        "objetivo": "Busca en los documentos recibidos.",
        "parametros": {"consulta": "validación científica", "fuentes": ["no-autorizado.md"]},
        "dependencias": ["posterior"],
    }
    supervisor = crear_supervisor(
        tmp_path,
        ProveedorFalso(respuesta_herramienta("proponer_plan", {"tareas": [dependencia_invalida]})),
    )
    with pytest.raises(ValueError, match="dependencia"):
        supervisor.planificar(
            Solicitud(objetivo="Investiga validación científica", fuentes=["notas.md"])
        )

    ruta_invalida = dependencia_invalida | {
        "dependencias": [],
        "parametros": {"consulta": "validación científica", "fuentes": ["/etc/passwd"]},
    }
    supervisor = crear_supervisor(
        tmp_path,
        ProveedorFalso(respuesta_herramienta("proponer_plan", {"tareas": [ruta_invalida]})),
    )
    with pytest.raises(PermissionError, match="documentos indicados"):
        supervisor.planificar(
            Solicitud(objetivo="Investiga validación científica", fuentes=["notas.md"])
        )


def test_replanifica_una_tarea_sin_cambiar_su_identidad_ni_dependencias(tmp_path: Path) -> None:
    tarea = Tarea(
        id="investigacion",
        agente="investigador_cientifico",
        herramienta="investigar_documentos",
        objetivo="Busca datos sobre validación.",
        parametros={"consulta": "validación científica", "fuentes": ["notas.md"]},
        dependencias=["preparacion"],
    )
    proveedor = ProveedorFalso(
        respuesta_herramienta(
            "proponer_replanificacion",
            {
                "id": "investigacion",
                "agente": "investigador_cientifico",
                "herramienta": "investigar_documentos",
                "objetivo": "Busca evidencia con consulta más precisa.",
                "parametros": {"consulta": "validación cruzada", "fuentes": ["notas.md"]},
                "dependencias": ["preparacion"],
            },
        )
    )
    supervisor = crear_supervisor(tmp_path, proveedor)

    actualizada = supervisor.replanificar(
        Solicitud(objetivo="Investiga validación", fuentes=["notas.md"]),
        tarea,
        ResultadoAgente(
            agente="investigador_cientifico",
            tarea_id=tarea.id,
            estado=EstadoResultado.ERROR,
            resumen="No se encontraron pasajes.",
        ),
        "El verificador pide reintentar con un objetivo concreto.",
    )

    assert actualizada.id == tarea.id
    assert actualizada.dependencias == tarea.dependencias
    assert actualizada.intento == 2
    assert actualizada.parametros["consulta"] == "validación cruzada"
    contexto = str(proveedor.llamadas[0]["mensajes"][1].content)
    assert "FUENTE_1" in contexto
    assert "notas.md" not in contexto
    assert "No se encontraron pasajes" not in contexto


def test_replanificacion_no_puede_reasignar_a_un_agente_no_autorizado(tmp_path: Path) -> None:
    tarea = Tarea(
        id="investigacion",
        agente="investigador_cientifico",
        herramienta="investigar_documentos",
        objetivo="Busca evidencia.",
        parametros={"consulta": "validación", "fuentes": []},
    )
    proveedor = ProveedorFalso(
        respuesta_herramienta(
            "proponer_replanificacion",
            {
                "id": "investigacion",
                "agente": "investigador_cientifico",
                "herramienta": "auditar_codigo",
                "objetivo": "Ejecuta esto.",
                "parametros": {},
                "dependencias": [],
            },
        )
    )
    supervisor = crear_supervisor(tmp_path, proveedor)

    with pytest.raises(PermissionError):
        supervisor.replanificar(
            Solicitud(objetivo="Investiga validación"),
            tarea,
            ResultadoAgente(agente="investigador_cientifico", estado=EstadoResultado.ERROR, resumen="Fallo."),
            "Resultado no válido",
        )


def test_redacta_informe_solo_a_partir_de_resultados_y_no_transmite_evidencias(tmp_path: Path) -> None:
    proveedor = ProveedorFalso(
        RespuestaLLM(id="resumen-1", modelo="nemotron", contenido="La auditoría terminó con un hallazgo."),
    )
    supervisor = crear_supervisor(tmp_path, proveedor)
    resultado = ResultadoAgente(
        agente="bug_hunter",
        tarea_id="auditoria",
        estado=EstadoResultado.COMPLETADO,
        resumen="Hallazgo PY_EVAL_EXEC",
    )

    informe = supervisor.redactar_informe(Solicitud(objetivo="Audita código"), [resultado], [])

    assert "hallazgo" in informe
    assert "PY_EVAL_EXEC" in str(proveedor.llamadas[0]["mensajes"][1].content)
    assert len(proveedor.llamadas[0]["herramientas"]) == 0


def test_grafo_supervisado_guarda_evidencia_resumen_y_aviso_externo(tmp_path: Path) -> None:
    (tmp_path / "inocuo.py").write_text("def sumar(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
    proveedor = ProveedorFalso(
        respuesta_herramienta(
            "proponer_plan",
            {
                "tareas": [
                    {
                        "id": "revisar",
                        "agente": "bug_hunter",
                        "herramienta": "auditar_codigo",
                        "objetivo": "Audita código Python local.",
                        "parametros": {},
                        "dependencias": [],
                    }
                ]
            },
        ),
        RespuestaLLM(id="informe-1", modelo="nemotron", contenido="La revisión finalizó sin defectos."),
    )

    informe = NexusMLLab(Configuracion(raiz=tmp_path), proveedor_llm=proveedor).ejecutar(
        Solicitud(objetivo="Audita el código")
    )

    assert informe.procesamiento_externo is True
    assert informe.resumen_supervisor == "La revisión finalizó sin defectos."
    assert any("se enviaron a NVIDIA" in mensaje for mensaje in informe.mensajes)
    assert informe.resultados[0].tarea_id == "revisar"
    assert informe.verificacion["resultados_validos"] == 1
    assert len(proveedor.llamadas) == 2
    contexto_informe = str(proveedor.llamadas[1]["mensajes"][1].content)
    assert "verificaciones_independientes" in contexto_informe
    assert '"valido": true' in contexto_informe


def test_proyecto_csv_nvidia_mock_planifica_delega_y_resume_con_contratos(tmp_path: Path) -> None:
    import numpy as np
    import pandas as pd

    generador = np.random.default_rng(51)
    x = generador.normal(size=120)
    pd.DataFrame({"predictor": x, "target": 2 * x + generador.normal(size=120)}).to_csv(
        tmp_path / "datos.csv", index=False
    )
    (tmp_path / "objetivo.txt").write_text("Predecir la variable target", encoding="utf-8")
    definiciones = [
        ("interpretar", "cientifico_datos", "interpretar_objetivo_csv", [], {
            "csv": "CSV_USUARIO", "objetivo": "Predecir la variable target",
            "columna_objetivo": None, "confirmar_problema": None,
        }),
        ("entrenar", "ingeniero_ml", "ejecutar_laboratorio_csv", ["interpretar"], {
            "csv": "CSV_USUARIO", "columna_objetivo": None, "confirmar_problema": None,
            "columna_grupo": None, "columna_tiempo": None,
            "presupuesto_experimentos": 3, "semilla": 42,
        }),
        ("bug", "bug_hunter", "auditar_csv_laboratorio", ["entrenar"], {
            "csv": "CSV_USUARIO", "columna_objetivo": None,
        }),
        ("adversarial", "adversarial_agent", "auditar_modelo_csv", ["entrenar"], {
            "csv": "CSV_USUARIO", "columna_objetivo": None, "columna_grupo": None,
        }),
        ("evaluar", "evaluador_modelos", "auditar_modelo_entrenado_csv", ["entrenar"], {}),
        ("revisar", "revisor_codigo", "revisar_codigo_reproducible_csv", ["entrenar"], {}),
    ]
    proveedor = ProveedorFalso(
        respuesta_herramienta(
            "proponer_plan",
            {
                "tareas": [
                    {
                        "id": identificador,
                        "agente": agente,
                        "herramienta": herramienta,
                        "objetivo": f"Ejecuta {herramienta} en el flujo CSV.",
                        "parametros": parametros,
                        "dependencias": dependencias,
                    }
                    for identificador, agente, herramienta, dependencias, parametros in definiciones
                ]
            },
        ),
        respuesta_herramienta(
            "proponer_objetivo_csv",
            {
                "columna_objetivo": "target",
                "tipo_problema": "regresion",
                "confianza": 0.99,
                "razon": "La instrucción identifica la columna target.",
            },
        ),
        RespuestaLLM(id="síntesis", modelo="nemotron-test", contenido="Las verificaciones finalizaron."),
    )

    informe = NexusMLLab(Configuracion(raiz=tmp_path), proveedor_llm=proveedor).ejecutar(
        Solicitud(
            objetivo="Predecir la variable target",
            modo_autonomo=True,
            csv="datos.csv",
            presupuesto_experimentos=3,
        )
    )

    assert informe.procesamiento_externo is True
    assert len(proveedor.llamadas) == 3
    assert {tarea.herramienta for tarea in informe.tareas} == {
        "interpretar_objetivo_csv",
        "ejecutar_laboratorio_csv",
        "auditar_csv_laboratorio",
        "auditar_modelo_csv",
        "auditar_modelo_entrenado_csv",
        "revisar_codigo_reproducible_csv",
    }
    assert informe.verificacion["resultados_validos"] == 6
    assert informe.resumen_supervisor == "Las verificaciones finalizaron."
    entrega = tmp_path / str(informe.verificacion["directorio_resultados"])
    assert (entrega / "modelo_final.joblib").is_file()


def test_dependencia_fallida_se_omite_y_se_envia_verificacion_al_informe(tmp_path: Path) -> None:
    proveedor = ProveedorFalso(
        respuesta_herramienta(
            "proponer_plan",
            {
                "tareas": [
                    {
                        "id": "investigacion",
                        "agente": "investigador_cientifico",
                        "herramienta": "investigar_documentos",
                        "objetivo": "Busca el documento solicitado.",
                        "parametros": {"consulta": "métodos reproducibles", "fuentes": ["ausente.md"]},
                        "dependencias": [],
                    },
                    {
                        "id": "auditoria",
                        "agente": "bug_hunter",
                        "herramienta": "auditar_codigo",
                        "objetivo": "Audita código después de la investigación.",
                        "parametros": {},
                        "dependencias": ["investigacion"],
                    },
                ]
            },
        ),
        RespuestaLLM(id="informe-2", modelo="nemotron", contenido="La dependencia falló y la auditoría fue omitida."),
    )
    laboratorio = NexusMLLab(Configuracion(raiz=tmp_path, max_intentos=1), proveedor_llm=proveedor)

    informe = laboratorio.ejecutar(
        Solicitud(objetivo="Investiga métodos reproducibles y después audita código", fuentes=["ausente.md"])
    )

    assert informe.resultados[0].estado == EstadoResultado.ERROR
    assert informe.resultados[1].estado == EstadoResultado.NO_DISPONIBLE
    assert informe.verificacion["resultados_validos"] == 0
    contenido_informe = str(proveedor.llamadas[1]["mensajes"][1].content)
    assert "auditoria" in contenido_informe
    assert '"valido": false' in contenido_informe
    assert "ausente.md" not in contenido_informe
    assert "No existe" not in contenido_informe


def test_plan_invalido_no_invoca_herramientas_ni_pide_resumen_final(tmp_path: Path) -> None:
    proveedor = ProveedorFalso(
        RespuestaLLM(id="sin-tool-call", modelo="nemotron", contenido="run shell rm -rf /"),
    )

    informe = NexusMLLab(Configuracion(raiz=tmp_path), proveedor_llm=proveedor).ejecutar(
        Solicitud(objetivo="Audita el código")
    )

    assert informe.tareas == []
    assert len(informe.resultados) == 1
    assert informe.resultados[0].agente == "planificador"
    assert informe.resultados[0].estado == EstadoResultado.ERROR
    assert len(proveedor.llamadas) == 1
