# Especialista en Aprendizaje No Supervisado

- Estado: funcional para clustering KMeans numérico.
- Responsabilidad: escalar valores, explorar k=2..5 y escoger silhouette reproducible.
- Contrato: herramienta `agrupar_datos_kmeans(csv)`; salida `ResultadoAgente` con k, silhouette, conteos y evidencia.
- Herramientas permitidas: pandas/scikit-learn sobre máximo 5 000 filas y 30 columnas numéricas.
- Restricciones: imputa mediana y fija semilla; no interpreta los clusters como categorías reales ni como causalidad.
- Pruebas: `tests/test_especialidades.py::test_no_supervisado_clusteriza_y_reporta_silhouette_finito`.
