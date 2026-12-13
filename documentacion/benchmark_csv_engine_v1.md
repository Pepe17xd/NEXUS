# Protocolo de medición del CSV Engine — Beta 1.0

Esta nota conserva el método de comparación utilizado durante el desarrollo. Las mediciones de las ejecuciones locales y los resultados de los casos de prueba no se incluyen en el repositorio público; no son una referencia generalizable del rendimiento de NEXUS.

## Qué debe comparar una medición

- Mismo conjunto de datos, instrucción, objetivo, semilla, particiones, candidatos y versiones de bibliotecas.
- Medición separada de duración total del flujo y duración de las tareas/modelos; el tiempo total de NEXUS incluye planificación, verificaciones, auditorías, informes y publicación.
- Concurrencia observada, no solo el valor configurado. Una única pareja de corridas no permite inferir mejora estable.
- RSS del proceso completo identificado como pico del proceso, no como consumo exclusivo de un estimador o tarea.
- Baseline Scikit-learn con las mismas filas, transformaciones, folds y holdout. El baseline documentado se ejecuta después de fijar el candidato y no interviene en la selección.

## Alcance y límites

El CLI permite configurar entre uno y cuatro trabajadores; el valor predeterminado es dos. El entrenamiento restringe hilos numéricos internos para evitar paralelismo anidado. La sincronía de los manejadores y la falta de cuotas duras de memoria limitan lo que puede concluirse sobre aislamiento y carga.

No se afirma que NEXUS sea más rápido o predictivamente superior que Scikit-learn. Para una comparación de rendimiento se requieren repeticiones alternadas en hardware documentado, intervalos de incertidumbre y condiciones equivalentes de proceso. Para detalles del control de concurrencia, consulte [arquitectura_csv_engine_v1.md](arquitectura_csv_engine_v1.md).
