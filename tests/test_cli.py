from pathlib import Path

from nexus_ml_lab.cli import main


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
