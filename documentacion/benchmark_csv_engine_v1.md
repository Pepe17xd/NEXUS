# Medición de CSV Engine v1.0

## Condiciones

- Fecha: 2026-12-12.
- Entrada: copia del `caso_prueba_01/estudiantes.csv` y la misma instrucción `objetivo.txt`.
- Mismos bytes de dataset, objetivo `nota_final`, semilla 42 y cinco candidatos.
- Dos ejecuciones reales por CLI: `--max-agentes-concurrentes 1` y `--max-agentes-concurrentes 2`.
- Ambas seleccionaron Regresión lineal y emitieron seis resultados con seis verificaciones válidas. Las métricas holdout fueron idénticas (MAE 1.775559, RMSE 2.279987, R² 0.548282). Los manifiestos de ambas entregas pasaron.
- El proceso observó 14 CPUs lógicas. El DataFrame usó 74 391 bytes; el RSS es el pico del proceso completo.

## Tiempo y memoria observados

| Medida | 1 trabajador | 2 trabajadores |
| --- | ---: | ---: |
| Concurrencia observada | 1 | 2 |
| Duración LangGraph | 1.5121 s | 1.1582 s |
| Duración total | 1.9774 s | 2.3403 s |
| RSS pico del proceso | 269.676 MB | 270.488 MB |

En esta pareja, el grafo con dos trabajadores acabó 0.3539 s (23.4%) antes; la ejecución completa con dos trabajadores tardó 0.3628 s (18.3%) más. Es una sola pareja secuencial y no se alternó el orden. La diferencia puede deberse a variación temporal o carga de recursos; no demuestra que la concurrencia mejore el rendimiento global. Dos agentes se solaparon realmente.

## Referencia Scikit-learn

El pipeline lineal de referencia usó las mismas particiones y transformaciones: 0.1103 s para CV y 0.0116 s para el ajuste/holdout adicional. En este dataset NEXUS seleccionó esa misma Regresión lineal, así que la calidad no fue superior a la referencia. El tiempo de referencia solo cubre esas operaciones de modelo; el total de NEXUS también incluye planificación, verificación, auditorías, escritura de informes, gráficos y manifiesto. No es una comparación end-to-end de coste equivalente.

## Límites

No hay repeticiones suficientes para intervalos de confianza, ni aislamiento de proceso o cuota dura de RAM. El RSS no atribuye memoria a una tarea. Antes de cambiar el valor por defecto de concurrencia se necesitan varias ejecuciones alternadas y medidas de carga en el hardware objetivo. La configuración queda limitada a uno o dos agentes por defecto; el CLI permite elegir de uno a cuatro.
