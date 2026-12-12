from pathlib import Path

import numpy as np
import pandas as pd

from nexus_ml_lab.agentes.bug_hunter import auditar, auditar_dataframe
from nexus_ml_lab.configuracion import Configuracion


def test_bug_hunter_detecta_patrones_ast_con_linea_de_evidencia(tmp_path: Path) -> None:
    (tmp_path / "modulo.py").write_text(
        "def peligro(entrada):\n"
        "    return eval(entrada)\n"
        "\n"
        "def matematicamente_invalido(valor):\n"
        "    return valor / 0, np.nan == valor\n"
        "\n"
        "try:\n"
        "    pass\n"
        "except:\n"
        "    pass\n",
        encoding="utf-8",
    )
    resultado = auditar(Configuracion(raiz=tmp_path))
    codigos = {hallazgo.codigo for hallazgo in resultado.hallazgos}
    assert "PY_EVAL_EXEC" in codigos
    assert "PY_EXCEPT_AMPLIO" in codigos
    assert "PY_DIVISION_CERO" in codigos
    assert "PY_COMPARACION_NAN" in codigos
    assert all(hallazgo.evidencias for hallazgo in resultado.hallazgos)


def test_bug_hunter_detecta_defectos_y_fuga_en_dataframe() -> None:
    tabla = pd.DataFrame(
        {
            "objetivo": [0.0, 1.0, 1.0, np.inf],
            "copia_objetivo": [0.0, 1.0, 1.0, np.inf],
            "constante": [2, 2, 2, 2],
            "incompleta": [None, 1, 1, 0],
        }
    )
    hallazgos = auditar_dataframe(tabla, "objetivo")
    codigos = {hallazgo.codigo for hallazgo in hallazgos}
    assert {
        "FUGA_COLUMNA_OBJETIVO",
        "DATOS_AUSENTES",
        "DATOS_CONSTANTES",
        "DATOS_INFINITOS",
    } <= codigos


def test_bug_hunter_revisa_dependencias_instaladas(tmp_path: Path) -> None:
    (tmp_path / "requirements.txt").write_text("numpy<0\nnexus-lab-paquete-inexistente-8675309>=1\n", encoding="utf-8")
    resultado = auditar(Configuracion(raiz=tmp_path))
    codigos = {hallazgo.codigo for hallazgo in resultado.hallazgos}
    assert "DEP_VERSION_INCOMPATIBLE" in codigos
    assert "DEP_NO_INSTALADA" in codigos


def test_bug_hunter_no_marca_como_error_el_chmod_privado_opcional() -> None:
    raiz = Path(__file__).parents[1]
    resultado = auditar(
        Configuracion(raiz=raiz),
        ruta="nexus_ml_lab/configuracion.py",
    )
    assert "PY_EXCEPT_PASS" not in {hallazgo.codigo for hallazgo in resultado.hallazgos}


def test_bug_hunter_sigue_marcando_excepciones_silenciadas_reales(tmp_path: Path) -> None:
    (tmp_path / "silencios.py").write_text(
        "try:\n"
        "    guardar_resultado()\n"
        "except OSError:\n"
        "    pass\n"
        "\n"
        "try:\n"
        "    os.chmod(ruta, 0o755)\n"
        "except OSError:\n"
        "    pass\n",
        encoding="utf-8",
    )
    resultado = auditar(Configuracion(raiz=tmp_path))
    hallazgos = [hallazgo for hallazgo in resultado.hallazgos if hallazgo.codigo == "PY_EXCEPT_PASS"]
    assert len(hallazgos) == 2
