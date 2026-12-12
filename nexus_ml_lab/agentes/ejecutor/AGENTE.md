# Ejecutor

- Estado: funcional.
- Responsabilidad: invocar funciones registradas, revisar permisos y respetar aprobación explícita si una herramienta la requiere.
- Contrato: recibe `Tarea`, `Solicitud` y un límite monotónico; devuelve `ResultadoAgente` asociado al identificador de la tarea.
- Herramientas permitidas: solo manejadores enumerados en `agentes/ejecutor`; cada uno tiene permiso y esquema de parámetros propios.
- Restricciones: no hay `eval`, shell, subprocess, ejecución de notebooks ni acceso arbitrario a rutas.
- Pruebas: `tests/test_seguridad.py`, `tests/test_supervisor_nemotron.py` y `tests/test_especialidades.py` comprueban permisos, herramientas cerradas, aprobación y evidencia de resultados.

