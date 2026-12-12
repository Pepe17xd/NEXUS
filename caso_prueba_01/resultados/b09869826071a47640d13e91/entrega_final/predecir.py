"""Lanzador de inferencia para una entrega NEXUS ML LAB verificada."""

from __future__ import annotations

import sys
from pathlib import Path

directorio = Path(__file__).resolve().parent
raices = [padre for padre in directorio.parents if (padre / ".nexus_ml_lab").is_dir()]
if not raices:
    raise SystemExit("No se encontró la raíz NEXUS con su directorio de experimentos local.")
raiz = raices[0]
sys.path.insert(0, str(raiz))
from nexus_ml_lab.cli import main

raise SystemExit(main([
    "predecir-csv",
    "--raiz", str(raiz),
    "--artefactos", str(directorio),
    *sys.argv[1:],
]))
