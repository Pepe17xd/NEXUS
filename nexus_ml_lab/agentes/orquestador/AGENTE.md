# Orquestador

- Estado: funcional.
- Responsabilidad: crear un experimento aislado, iniciar el grafo LangGraph y consolidar solo resultados validados.
- Contrato: recibe `Solicitud`; produce `InformeEjecucion` y `resultado.json` privado con tareas, salidas, verificaciones y metadatos del experimento.
- Herramientas permitidas: coordinación interna del grafo y escritura del informe en el directorio privado de la ejecución.
- Restricciones: no ejecuta comandos, no concede permisos y no lee archivos directamente.
- Pruebas: `tests/test_flujo.py` y `tests/test_supervisor_nemotron.py` comprueban ejecución, persistencia aislada y coordinación supervisada. La evidencia es el informe tipado y el registro de operaciones.

