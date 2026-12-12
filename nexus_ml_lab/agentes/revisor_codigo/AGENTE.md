# Revisor de código

- Estado: funcional para revisión estática del proyecto y de la fuente CSV reproducible.
- Responsabilidad: señalar problemas de mantenibilidad y revisar sintaxis, imports y llamadas prohibidas del script exportado.
- Contratos: `revisar_mantenibilidad_python()` y `revisar_codigo_reproducible_csv()`; devuelven `ResultadoAgente` con códigos de hallazgo y evidencia.
- Herramientas permitidas: lectura confinada de Python, análisis AST y fuente generada guardada en la sesión del experimento.
- Restricciones: nunca ejecuta código; la revisión del script generado no equivale a una prueba de sandbox ni análisis semántico completo.
- Pruebas: `tests/test_especialidades.py::test_revisor_codigo_entrega_evidencia_de_mantenibilidad` y `tests/test_proyecto_csv_autonomo.py`.
