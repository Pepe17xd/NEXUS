from pathlib import Path

from nexus_ml_lab.agentes.ejecutor import Ejecutor
from nexus_ml_lab.agentes.planificador import Planificador
from nexus_ml_lab.catalogo import AGENTES, agentes_disponibles
from nexus_ml_lab.configuracion import Configuracion
from nexus_ml_lab.modelos import Solicitud
from nexus_ml_lab.seguridad import RegistroOperaciones


def test_las_dieciocho_carpetas_tienen_instrucciones_y_estado_explicito() -> None:
    raiz_agentes = Path(__file__).parents[1] / "nexus_ml_lab" / "agentes"
    assert len(AGENTES) == 18
    for agente in AGENTES:
        carpeta = raiz_agentes / agente.identificador
        assert (carpeta / "AGENTE.md").is_file()
        instrucciones = (carpeta / "AGENTE.md").read_text(encoding="utf-8")
        assert "Estado:" in instrucciones
        assert "Responsabilidad" in instrucciones
        assert "Herramientas permitidas" in instrucciones
        assert "Pruebas" in instrucciones or "Pruebas requeridas" in instrucciones


def test_los_dieciocho_perfiles_tienen_una_capacidad_o_rol_de_coordinacion() -> None:
    funcionales = agentes_disponibles()
    assert len(funcionales) == 18
    assert {agente.identificador for agente in funcionales} == {
        "orquestador",
        "planificador",
        "ejecutor",
        "verificador",
        "investigador_cientifico",
        "cientifico_datos",
        "ingeniero_ml",
        "especialista_deep_learning",
        "especialista_computer_vision",
        "especialista_nlp",
        "especialista_reinforcement_learning",
        "especialista_series_temporales",
        "especialista_aprendizaje_no_supervisado",
        "especialista_optimizacion",
        "bug_hunter",
        "adversarial_agent",
        "evaluador_modelos",
        "revisor_codigo",
    }
    configuracion = Configuracion(raiz=Path.cwd())
    ejecutor = Ejecutor(configuracion, RegistroOperaciones(configuracion))
    herramientas = {capacidad["agente"] for capacidad in ejecutor.capacidades_publicas()}
    assert herramientas == {
        "investigador_cientifico",
        "cientifico_datos",
        "ingeniero_ml",
        "especialista_deep_learning",
        "especialista_computer_vision",
        "especialista_nlp",
        "especialista_reinforcement_learning",
        "especialista_series_temporales",
        "especialista_aprendizaje_no_supervisado",
        "especialista_optimizacion",
        "evaluador_modelos",
        "revisor_codigo",
        "bug_hunter",
        "adversarial_agent",
    }


def test_planificador_no_inventa_capacidades_fuera_de_su_alcance(tmp_path: Path) -> None:
    planificador = Planificador(Configuracion(raiz=tmp_path))
    tareas, mensajes = planificador.planificar(Solicitud(objetivo="Entrena una red neuronal convolucional"))
    assert tareas == []
    assert any("no hay una herramienta habilitada" in mensaje.lower() for mensaje in mensajes)


def test_planificador_local_enruta_mlp_y_nlp_solo_con_entradas_requeridas(tmp_path: Path) -> None:
    planificador = Planificador(Configuracion(raiz=tmp_path))
    solicitud = Solicitud(
        objetivo="Entrena una red neuronal y un clasificador NLP",
        csv="datos.csv",
        columna_objetivo="etiqueta",
        columna_texto="texto",
    )

    tareas, _ = planificador.planificar(solicitud)

    assert {(tarea.agente, tarea.herramienta) for tarea in tareas} == {
        ("especialista_deep_learning", "entrenar_mlp_tabular"),
        ("especialista_nlp", "clasificar_texto_tfidf"),
    }


def test_planificador_elimina_rutas_repetidas_y_ajusta_limite_sin_falso_aviso(tmp_path: Path) -> None:
    planificador = Planificador(Configuracion(raiz=tmp_path, max_tareas=2))
    solicitud = Solicitud(
        objetivo="Audita datos y solicita un perfil de datos",
        csv="datos.csv",
        columna_objetivo="etiqueta",
    )

    tareas, mensajes = planificador.planificar(solicitud)

    assert len(tareas) == 2
    assert len({tarea.id for tarea in tareas}) == 2
    assert any("ruta repetida" in mensaje.lower() for mensaje in mensajes)
    assert not any("plan se limitó" in mensaje.lower() for mensaje in mensajes)
