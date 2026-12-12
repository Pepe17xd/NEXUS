from pathlib import Path

from nexus_ml_lab.agentes.investigador_cientifico import investigar
from nexus_ml_lab.configuracion import Configuracion
from nexus_ml_lab.modelos import EstadoResultado


def test_investigador_devuelve_citas_locales_con_linea(tmp_path: Path) -> None:
    documento = tmp_path / "notas.md"
    documento.write_text("Primera línea.\nValidación cruzada evita fuga de datos.\n", encoding="utf-8")
    resultado = investigar("validación cruzada fuga", Configuracion(raiz=tmp_path))
    assert resultado.estado == EstadoResultado.COMPLETADO
    assert resultado.evidencias[0].fuente == "notas.md"
    assert resultado.evidencias[0].linea_inicio == 2
    assert "fuga" in resultado.evidencias[0].extracto


def test_investigador_no_inventa_evidencia_ni_lee_credenciales(tmp_path: Path) -> None:
    (tmp_path / "notas.md").write_text("Contenido inocuo.", encoding="utf-8")
    (tmp_path / ".env").write_text("TOKEN=secreto", encoding="utf-8")
    resultado = investigar("unicornio inexistente", Configuracion(raiz=tmp_path))
    assert resultado.estado == EstadoResultado.SIN_EVIDENCIA
    assert resultado.evidencias == []
    assert "secreto" not in resultado.model_dump_json()
