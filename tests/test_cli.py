from pathlib import Path

import nexus_ml_lab.cli as cli
from nexus_ml_lab.modelos import EstadoResultado, InformeEjecucion, ResultadoAgente

main = cli.main


def test_cli_investigar_ejecuta_el_flujo_y_muestra_informe(tmp_path: Path, capsys) -> None:
    (tmp_path / "fuente.md").write_text("La validación cruzada ayuda a prevenir data leakage.\n", encoding="utf-8")
    codigo = main(
        [
            "investigar",
            "validación cruzada token=credencial-prueba-no-imprimir",
            "--raiz",
            str(tmp_path),
            "--fuente",
            "fuente.md",
        ]
    )
    salida = capsys.readouterr().out
    assert codigo == 0
    assert "Informe verificado de NEXUS ML LAB" in salida
    assert "investigador_cientifico" in salida
    assert "fuente.md" in salida
    assert "credencial-prueba-no-imprimir" not in salida


def test_cli_nvidia_sin_clave_falla_antes_de_hacer_solicitudes(
    tmp_path: Path,
    capsys,
    monkeypatch,
) -> None:
    monkeypatch.setenv("NEXUS_LLM_PROVIDER", "nvidia")
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)

    codigo = main(["ejecutar", "Audita el código", "--raiz", str(tmp_path)])

    salida = capsys.readouterr()
    assert codigo == 2
    assert "NVIDIA_API_KEY" in salida.err
    assert "Informe verificado" not in salida.out


def test_cli_informa_fallo_real_del_supervisor_sin_codigo_de_exito(
    tmp_path: Path,
    capsys,
    monkeypatch,
) -> None:
    (tmp_path / "objetivo.txt").write_text("Predecir abandono.", encoding="utf-8")
    monkeypatch.setenv("NEXUS_LLM_PROVIDER", "nvidia")
    monkeypatch.setenv("NVIDIA_API_KEY", "clave-prueba-no-imprimir")

    class ProveedorFalso:
        def __init__(self, *_: object, **__: object) -> None:
            pass

        def cerrar(self) -> None:
            pass

    class LaboratorioFalso:
        def __init__(self, *_: object, **__: object) -> None:
            pass

        def ejecutar(self, solicitud: object) -> InformeEjecucion:
            return InformeEjecucion(
                id_ejecucion="prueba-fallo-supervisor",
                objetivo="Predecir abandono.",
                tareas=[],
                resultados=[
                    ResultadoAgente(
                        agente="planificador",
                        estado=EstadoResultado.ERROR,
                        resumen="Falló la comunicación con el proveedor.",
                    )
                ],
                verificacion={"tareas_planeadas": 0},
                directorio_experimento=tmp_path,
                procesamiento_externo=True,
            )

    monkeypatch.setattr(cli, "ProveedorNemotron", ProveedorFalso)
    monkeypatch.setattr(cli, "NexusMLLab", LaboratorioFalso)

    codigo = main(
        [
            "proyecto-csv",
            "--raiz",
            str(tmp_path),
            "--csv",
            "clientes.csv",
            "--instruccion",
            "objetivo.txt",
            "--supervisor-nvidia",
        ]
    )

    salida = capsys.readouterr()
    assert codigo == 3
    assert "no se utilizó el planificador offline" in salida.err
    assert "clave-prueba-no-imprimir" not in salida.out + salida.err
