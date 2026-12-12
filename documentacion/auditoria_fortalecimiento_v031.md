# Auditoría y fortalecimiento NEXUS ML LAB v0.3.1

Fecha: 2026-12-11

## Alcance

Se revisaron las tres entregas de `caso_prueba_01/resultados`, la configuración declarada en cada informe, los resultados adversariales, el código de entrenamiento/reproducción, el evaluador independiente, la concurrencia del grafo y el contrato del supervisor Nemotron. Las carpetas históricas se conservaron sin cambios. El inventario SHA-256 completo de los 36 archivos está en [auditoria_sha256_caso_prueba_01.json](auditoria_sha256_caso_prueba_01.json).

## Diagnóstico de reproducibilidad histórica

Las tres ejecuciones usan el mismo CSV (`6a221a46…734669`), la semilla 42 y las mismas versiones declaradas de Python 3.14.10, NumPy 2.5.5, Pandas 3.1.2, Scikit-learn 1.10.0 y Joblib 1.6.0. Sin embargo, no comparten toda la configuración de entrenamiento:

| Ejecución | Preprocesamiento | MAE holdout | RMSE holdout | R² holdout | MAE media CV | Caída R² gaussiana | Caída R² por extremos |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dc655931a4274b61` | `StandardScaler` | 1.775750 | 2.280188 | 0.548202 | 1.498355 | 0.003399 | 4.593004 |
| `3e9a86834c8a41a1` | `MinMaxScaler(clip=True)` | 1.775559 | 2.279987 | 0.548282 | 1.498588 | 0.002908 | 0.053522 |
| `568a89d8bd3943cd` | `MinMaxScaler(clip=True)` | 1.775559 | 2.279987 | 0.548282 | 1.498588 | 0.002908 | 0.053522 |

La diferencia de métricas de `dc…` no demuestra aleatoriedad con semilla repetida: esa ejecución usó un escalador distinto. El recorte de `MinMaxScaler(clip=True)` cambia los valores de holdout fuera del rango aprendido en train. Las ejecuciones `3e…` y `568…` son idénticas en métricas, estado JSON del modelo, Joblib, código reproducible, requisitos y gráfico; sus informes y registros operativos varían por metadatos propios de cada ejecución y duración. No hay evidencia de deriva aleatoria en el entrenamiento de esas dos ejecuciones.

Se detectó una inconsistencia real en la integridad declarada de las dos entregas anteriores a `568…`: el SHA-256 reportado para `modelo.json` y `reproducir.py` no coincide con los bytes archivados en `dc…` y `3e…`; el hash de `modelo.joblib` sí coincide. Los bytes de esos archivos de `3e…` coinciden con los de `568…`, por lo que no se observa corrupción del modelo; el defecto está en el cálculo/registro del hash antes de que el escritor añadiera el salto de línea final. En `568…` los tres hashes declarados coinciden. Las entregas históricas no tenían un manifiesto integral, por lo que se recalcularon ahora los hashes de todos sus archivos y se guardaron sin alterar los originales.

Desde esta versión, la semilla, el tamaño y estrategia de holdout, splitter, cantidad de folds, métrica CV, versiones de dependencias y límite de hilos forman parte de la configuración reproducible. Entrenamiento final, evaluación y script reproducible limitan BLAS/OpenMP a un hilo mediante `threadpoolctl`; cada estimador estocástico conserva su semilla fija. El paquete `threadpoolctl` ya estaba instalado en el entorno (3.8.0); se declara como dependencia directa, sin instalar paquetes.

## Auditoría adversarial

Los registros antiguos mezclaban dos pruebas distintas dentro de umbrales comunes. La caída de 4.593 en `dc…` es una caída absoluta de R²: el score pasó de 0.548202 a −4.044801 después de inyectar valores extremos. No significa una pérdida porcentual de 459.3% ni es comparable directamente con una métrica acotada. El ruido gaussiano fue leve en las tres ejecuciones. En `3e…` y `568…`, la caída extrema de 0.053522 quedó bajo el antiguo umbral 0.10.

Se reforzó la auditoría con estos cambios:

- Ruido gaussiano y extremos se conservan como resultados separados, cada uno con score inicial, score perturbado, delta absoluta y parámetros.
- El sigma gaussiano ahora se calcula usando solo train, se fija con semilla y se registra por predictor numérico.
- Los extremos se inyectan predictor por predictor, en ambos sentidos: mediana de train ±10 IQR. Se registran mediana, IQR, valor inyectado, dirección, filas afectadas y score antes/después por predictor. El informe identifica el predictor/dirección de peor caso.
- Clasificación usa F1 macro, coherente con la selección del modelo y menos engañosa ante clases desbalanceadas; regresión usa R².
- Una mejora o caída no finita no se convierte en un falso hallazgo positivo. Resultados no finitos pasan a “no aplicable” con la causa registrada.
- Los umbrales operan sobre caída absoluta: alerta informativa desde 0.10 y severidad alta desde 0.25. Son heurísticas, no significancia estadística. La explicación de cada hallazgo indica la métrica y recuerda que R² no tiene límite inferior.

La prueba no cubre ataques adaptativos, perturbaciones conjuntas optimizadas, cambios de etiqueta ni todas las distribuciones fuera de muestra.

## Verificación independiente

El Evaluador ya no acepta como evidencia suficiente los promedios CV declarados por el entrenador. Reconstruye por su cuenta cada candidato desde una lista cerrada de estimadores y vuelve a calcular CV solo sobre train; compara media, desviación y métrica, y verifica que el ganador recalculado sea el seleccionado. Además:

- Recalcula las métricas del holdout desde las predicciones en memoria.
- Comprueba disjunción de índices, tamaños de partición, estratificación y ausencia de la variable objetivo entre predictores.
- Comprueba que imputación, mínimos/máximos y escalado numérico coincidan con estadísticas de train; verifica categorías del codificador aprendidas desde train.
- Contrasta el estado data-only de `modelo.json` con objetivo, semilla, versiones, parámetros, preprocesamiento y métricas recalculadas.
- Lee `METADATOS` de `reproducir.py` como literal AST, sin importar ni ejecutar el script, y lo contrasta con dataset, split, candidatos, parámetros y columnas.
- Verifica hashes de `modelo.json`, `modelo.joblib` y `reproducir.py`; contrasta `requirements.txt` con los pins exactos.

El evaluador no carga `modelo.joblib`, porque Joblib/pickle puede ejecutar código al deserializarse. Verifica su hash y contrasta el pipeline en memoria con el estado JSON seguro. Cada entrega nueva contiene `manifiesto_sha256.json`, que cubre todos los archivos publicados salvo el manifiesto autorreferente. La verificación comprueba también el conjunto exacto de archivos, por lo que detecta contenido alterado, faltante o añadido.

Durante estas pruebas apareció y se corrigió otro defecto real: los faltantes categóricos normalizados como `pandas.NA` provocaban `TypeError` en `SimpleImputer` con las versiones instaladas. Entrenador y reproducidor convierten ahora esos faltantes a `numpy.nan` antes del pipeline. La prueba sintética de clasificación desbalanceada confirma el entrenamiento y la reproducción con categorías faltantes.

## Nemotron y modo offline

La inspección de `PlanificadorNemotron` confirma que las propuestas de plan/replanificación pasan por modelos Pydantic (`PlanPropuesto`, `TareaReplanificada`) y una lista cerrada de capacidades/permisos. El supervisor devuelve propuestas; el Ejecutor local mantiene la ejecución de herramientas y el Verifier evalúa los resultados. Las pruebas offline existentes cubren contratos, replanificación acotada, permisos y manejo HTTP simulado.

No se hizo una solicitud viva a NVIDIA. La prueba marcada `nvidia` se omitió por su guardia, que exige una clave y `NEXUS_EJECUTAR_PRUEBAS_NVIDIA=1`; esta auditoría no leyó ni mostró la clave. El modo offline sí se ejecutó de principio a fin.

## Rendimiento y concurrencia observados

En una ejecución autónoma sintética de 180 filas, con tres candidatos de regresión:

- Duración total observada: 2.24 s; duración del grafo: 1.24 s.
- Concurrencia configurada y concurrencia simultánea medida: 2; no se aumentó el límite.
- DataFrame: 16,247 bytes de memoria profunda.
- CV del entrenador: 0.46 s sumados en los tres candidatos; Random Forest ocupó 0.34 s. La repetición independiente de CV por el Evaluador ocupó 0.50 s.
- RSS máximo del proceso: 288.1 MiB en esa ejecución.

El RSS es el máximo residente del proceso desde su inicio e incluye la memoria previa del proceso de prueba; no representa consumo aislado del experimento. La muestra es pequeña y no sirve para extrapolar tiempos de datasets grandes. El coste principal observado es el ajuste/CV y su repetición independiente; ambas ejecuciones aportan evidencias separadas.

## Pruebas ejecutadas

- `pytest`: 82 aprobadas, 1 omitida por requerir autorización NVIDIA.
- Ruff: limpio.
- Mypy: limpio, 40 módulos fuente revisados.
- Casos autónomos nuevos: regresión no lineal con nulos, extremos y fuga; clasificación binaria desbalanceada con nulos categóricos y fuga; clasificación multiclase con AUC OVR.
- Pruebas unitarias adversariales: calibración gaussiana usando train, perturbaciones por predictor en ambos sentidos, umbrales y falsos positivos; verificación de alteración y archivos añadidos al manifiesto.
- Las pruebas de reproducción ejecutan el script generado en modo aislado y comparan selección/métricas reales.

## Deuda técnica

- La garantía de reproducibilidad es para configuración/versiones/plataforma comparables; versiones distintas de NumPy, Scikit-learn, BLAS, CPU u OS pueden producir diferencias numéricas.
- La partición CSV supervisada sigue siendo aleatoria. Series temporales, datos agrupados y validación causal requieren diseños de split específicos antes de interpretar resultados.
- El presupuesto temporal del laboratorio se evalúa entre candidatos; una llamada Scikit-learn sincrónica no se puede interrumpir en mitad del fit. El límite de concurrencia se conserva en 2 por defecto.
- No existe aún un límite de memoria por proceso ni una medición de RSS aislada por experimento.
- El umbral adversarial es heurístico y el conjunto de ataques es controlado, no adaptativo.
- `modelo.json` sigue siendo informativo; NEXUS no implementa un cargador de inferencia para ese formato. Joblib permanece ejecutable y no se debe cargar desde fuentes desconocidas.
- Falta la prueba viva NVIDIA, pendiente de autorización explícita y configuración local de la clave.
