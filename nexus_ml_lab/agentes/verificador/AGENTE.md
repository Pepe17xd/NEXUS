# Verificador

- Estado: funcional.
- Responsabilidad: validar el esquema, la evidencia por hallazgo, los estados y la finitud de métricas; pedir un reintento acotado ante errores.
- Contrato: recibe `Tarea` y `ResultadoAgente`; comprueba identidad de agente/tarea, estado, evidencia y métricas, y devuelve `(válido, motivo)` para gobernar reintentos y dependencias.
- Herramientas permitidas: validadores Pydantic y métricas del estado LangGraph.
- Restricciones: no modifica ni crea evidencias del agente auditado.
- Pruebas: `tests/test_flujo.py` y `tests/test_supervisor_nemotron.py`; la evidencia queda en cada entrada de `InformeEjecucion.verificacion`.

