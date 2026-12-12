# Evaluador de modelos

- Estado: funcional para comparación CV y evaluación independiente del experimento CSV activo.
- Responsabilidad: comparar baseline con Dummy; además recalcular métricas sobre holdout y revisar separación, selección CV e integridad de artefactos.
- Contratos: `evaluar_baselines_cv(csv, columna_objetivo)` y `auditar_modelo_entrenado_csv()`; ambos devuelven `ResultadoAgente` con métricas y evidencia.
- Herramientas permitidas: pipelines sklearn conocidos para baseline; lectura de solo sesión del modelo y manifiestos/hash de los artefactos del experimento.
- Restricciones: no modifica ni deserializa artefactos; no confía en métricas del entrenador sin recalcularlas. La evaluación no convierte un hallazgo adversarial en garantía general de robustez.
- Pruebas: `tests/test_especialidades.py::test_evaluador_compara_baseline_y_dummy_con_metricas_validas` y `tests/test_proyecto_csv_autonomo.py`.
