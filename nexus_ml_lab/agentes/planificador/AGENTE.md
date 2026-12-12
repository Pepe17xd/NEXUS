# Planificador

- Estado: funcional.
- Responsabilidad: en modo local, traducir objetivos reconocidos a tareas tipadas, imponer dependencias y habilitar el modo autónomo CSV; con NVIDIA activo, validar planes de las rutas generales.
- Contrato: recibe `Solicitud` y produce tareas `Tarea` más mensajes; el modo supervisado valida herramientas, permisos, esquemas y referencias antes de ejecutar.
- Herramientas permitidas: catálogo de capacidades y esquemas Pydantic; no accede a archivos ni ejecuta herramientas durante la planificación. La ruta CSV autónoma ordena interpretación, entrenamiento y auditorías dependientes.
- Restricciones: el modelo no puede cambiar permisos, rutas declaradas ni dependencias ya verificadas; el plan se limita por `max_tareas` y los reintentos por `max_intentos`. LangGraph ejecuta como máximo dos tareas independientes a la vez.
- Pruebas: `tests/test_catalogo.py` cubre rutas locales y capacidades; `tests/test_supervisor_nemotron.py` cubre contratos, rechazo de llamadas inválidas y replanificación. La evidencia son tareas validadas o errores tipados sin ejecución.

