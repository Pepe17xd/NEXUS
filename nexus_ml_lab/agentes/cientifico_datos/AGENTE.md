# Científico de datos

- Estado: funcional para perfilado e interpretación estructural de objetivos en CSV.
- Responsabilidad: perfilar columnas e identificar un objetivo solo cuando la instrucción lo distingue; pedir aclaración ante ambigüedad.
- Contratos: `perfilar_datos(csv)` devuelve `ResultadoAgente`; `interpretar_objetivo_csv(csv, objetivo, columna_objetivo?, confirmar_problema?)` devuelve una propuesta tipada con candidatos, puntuación, tipo y motivos.
- Herramientas permitidas: lectura de un CSV confinado y limitado; acceso opcional a `ProveedorChat` solo si NEXUS lo inyecta tras autorización explícita.
- Restricciones: no imprime valores de filas, no modifica ni entrena modelos. El modo local usa coincidencia explicable. Nemotron recibe solo instrucción y metadatos estructurales de columnas, nunca filas/valores; la salida debe referirse a una columna real.
- Pruebas: `tests/test_especialidades.py::test_cientifico_datos_informa_ausentes_constantes_y_duplicados_sin_valores_crudos` y `tests/test_proyecto_csv_autonomo.py`.
