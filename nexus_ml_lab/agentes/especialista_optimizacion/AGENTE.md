# Especialista en Optimización

- Estado: funcional para búsqueda tabular de regularización.
- Responsabilidad: elegir alpha de LogisticRegression por balanced accuracy estratificada.
- Contrato: herramienta `optimizar_clasificador_logistico(csv, columna_objetivo)`; salida `ResultadoAgente` con mejor alpha, folds y evaluaciones.
- Herramientas permitidas: GridSearchCV con cuatro valores fijos, tres folds y un solo worker.
- Restricciones: solo clasificación tabular de predictores numéricos; no acepta funciones objetivo ni código aportados por usuario.
- Pruebas: `tests/test_especialidades.py::test_optimizacion_busca_parametro_dentro_de_grid_limitado`.
