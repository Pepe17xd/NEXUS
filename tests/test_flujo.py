import errno
import json
import time
from pathlib import Path

from nexus_ml_lab.agentes.ejecutor import Ejecutor
from nexus_ml_lab.agentes.orquestador import NexusMLLab
from nexus_ml_lab.agentes.verificador import verificar_tarea
from nexus_ml_lab.agentes.verificador.grafo import construir_grafo
from nexus_ml_lab.configuracion import Configuracion
from nexus_ml_lab.modelos import EstadoResultado, ResultadoAgente, Solicitud, Tarea
from nexus_ml_lab.seguridad import RegistroOperaciones


def test_langgraph_ejecuta_tareas_independientes_y_guarda_informe(tmp_path: Path) -> None:
    (tmp_path / "notas.md").write_text(
        "La validación cruzada ayuda a detectar fuga entre particiones.\n", encoding="utf-8"
    )
    (tmp_path / "codigo.py").write_text("def inseguro(x):\n    return eval(x)\n", encoding="utf-8")
    (tmp_path / "datos.csv").write_text("valor,etiqueta,grupo\n0,0,a\n1,0,a\n2,1,b\n3,1,b\n", encoding="utf-8")
    laboratorio = NexusMLLab(Configuracion(raiz=tmp_path))
    informe = laboratorio.ejecutar(
        Solicitud(
            objetivo="Investiga validación cruzada, audita código y revisa robustez adversarial",
            csv="datos.csv",
            columna_objetivo="etiqueta",
            columna_grupo="grupo",
        )
    )
    agentes = {resultado.agente for resultado in informe.resultados}
    assert agentes == {"investigador_cientifico", "bug_hunter", "adversarial_agent"}
    assert len(informe.tareas) == 4
    assert informe.verificacion["resultados_validos"] == 4
    assert (informe.directorio_experimento / "resultado.json").is_file()
    guardado = json.loads((informe.directorio_experimento / "resultado.json").read_text(encoding="utf-8"))
    assert guardado["id_ejecucion"] == informe.id_ejecucion
    bitacora = (tmp_path / ".nexus_ml_lab" / "logs" / "operaciones.jsonl").read_text(encoding="utf-8")
    assert "auditar_datos_adversariales" in bitacora


def test_objetivo_no_soportado_no_inventa_agentes(tmp_path: Path) -> None:
    informe = NexusMLLab(Configuracion(raiz=tmp_path)).ejecutar(
        Solicitud(objetivo="Entrena una red convolucional para clasificar imágenes")
    )
    assert informe.tareas == []
    assert informe.resultados == []
    assert any("no hay una herramienta habilitada" in mensaje.lower() for mensaje in informe.mensajes)


def test_verificador_rechaza_salida_atribuida_a_otro_agente() -> None:
    tarea = Tarea(
        id="perfil",
        agente="cientifico_datos",
        herramienta="perfilar_datos",
        objetivo="Perfila datos tabulares.",
    )
    resultado = ResultadoAgente(
        agente="bug_hunter",
        tarea_id="perfil",
        estado=EstadoResultado.COMPLETADO,
        resumen="Se completó el trabajo.",
    )

    valido, motivo = verificar_tarea(tarea, resultado)

    assert not valido
    assert "agente distinto" in motivo


def test_verificador_pide_reintento_y_planificador_lo_limita(tmp_path: Path) -> None:
    informe = NexusMLLab(Configuracion(raiz=tmp_path)).ejecutar(
        Solicitud(
            objetivo="Investiga este documento local",
            fuentes=["no-existe.md"],
        )
    )
    assert len(informe.resultados) == 2
    assert all(resultado.estado.value == "error" for resultado in informe.resultados)
    assert informe.tareas[0].intento == 2
    assert any("replanificación" in mensaje.lower() for mensaje in informe.mensajes)


def test_planificador_registra_traceback_saneado_de_permission_error(tmp_path: Path) -> None:
    configuracion = Configuracion(raiz=tmp_path)
    registro = RegistroOperaciones(configuracion)
    solicitud = Solicitud(objetivo="Planifica una revisión del proyecto")

    class SupervisorConPermisoDenegado:
        def planificar(self, _: Solicitud) -> tuple[list[Tarea], list[str]]:
            raise PermissionError(errno.EACCES, "NVIDIA_API_KEY=secreto-de-prueba", "/privado/credencial.txt")

    grafo = construir_grafo(
        configuracion,
        registro,
        ejecutor_existente=Ejecutor(configuracion, registro),
        supervisor_existente=SupervisorConPermisoDenegado(),  # type: ignore[arg-type]
    )
    estado = grafo.invoke(
        {
            "id_ejecucion": "ejecucion-permiso-denegado",
            "solicitud": solicitud.model_dump(mode="json"),
            "resultados": [],
            "verificaciones": [],
            "mensajes": [],
            "indice": 0,
            "reintentar": False,
            "limite_monotonic": time.monotonic() + 30,
        }
    )

    bitacora = tmp_path / ".nexus_ml_lab" / "logs" / "operaciones.jsonl"
    eventos = [json.loads(linea) for linea in bitacora.read_text(encoding="utf-8").splitlines()]
    evento = next(item for item in eventos if item["evento"] == "error_planificacion")
    assert estado["resultados"][0]["estado"] == "error"
    assert evento["id_ejecucion"] == "ejecucion-permiso-denegado"
    assert evento["fase"] == "planificacion_supervisada"
    assert evento["tipo_error"] == "PermissionError"
    assert evento["errno"] == errno.EACCES
    assert evento["recurso"] == "credencial.txt"
    assert "secreto-de-prueba" not in json.dumps(evento)
    marcos = evento["cadena_excepciones"][0]["marcos"]
    assert any(marco["archivo"].endswith("test_flujo.py") for marco in marcos)
    assert any(marco["funcion"] == "planificar" for marco in marcos)
