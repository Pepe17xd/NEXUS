# Especialista en Series Temporales

- Estado: funcional para pronóstico univariado con rezagos.
- Responsabilidad: comparar regresión autorregresiva lineal con un baseline de último valor.
- Contrato: herramienta `pronosticar_serie_univariada(csv, columna_tiempo, columna_objetivo)`; salida `ResultadoAgente` con MAE/RMSE, horizonte y fechas de prueba.
- Herramientas permitidas: lectura confinada de CSV, conversión UTC, scikit-learn y partición cronológica.
- Restricciones: requiere veinte filas válidas, rechaza timestamps duplicados e infinitos; no afirma modelar estacionalidad ni causalidad.
- Pruebas: `tests/test_especialidades.py::test_series_temporales_usa_corte_cronologico_y_detecta_tiempos_duplicados`.
