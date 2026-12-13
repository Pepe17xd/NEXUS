# Laboratorio CSV de NEXUS ML LAB — Beta 1.0

## Uso

```bash
.venv/bin/python -m nexus_ml_lab laboratorio-csv \
  --raiz . \
  --csv ejemplos/clientes_demo.csv \
  --columna-objetivo abandono \
  --presupuesto-experimentos 5 \
  --semilla 42
```

Los tipos aceptados son clasificacion_binaria, clasificacion_multiclase y regresion. Puede indicar `--columna-grupo` para revisar diferencias descriptivas entre grupos, `--presupuesto-experimentos` entre 1 y 24 y `--presupuesto-segundos` entre 1 y 300. La semilla va de 0 a 2^31-1. Para un objetivo numérico ambiguo, NEXUS conserva la sugerencia y sus motivos y no entrena hasta recibir `--confirmar-problema` compatible; las opciones aparecen con `laboratorio-csv --help`.

## Proyecto autónomo desde una instrucción

El comando `proyecto-csv` acepta un CSV y un archivo de texto con el objetivo. No requiere elegir la columna ni el algoritmo:

```bash
.venv/bin/python -m nexus_ml_lab proyecto-csv --raiz . \
  --csv ejemplos/clientes_demo.csv --instruccion ejemplos/objetivo_demo.txt \
  --presupuesto-experimentos 5 --semilla 42
```

El Científico de Datos compara términos informativos de la instrucción con nombres de columnas normalizados y los contrasta con tipos, cardinalidad, constantes e identificadores del perfil. La propuesta conserva candidatos, puntuaciones y motivos. Si no supera los umbrales locales o el tipo numérico es ambiguo, los nodos de entrenamiento y auditoría dependientes no ejecutan sus herramientas. No hay regla asociada a un nombre de dataset o columna particular.

El plan autónomo usa el supervisor local determinista por defecto, incluso si existe una clave NVIDIA. Para autorizar a Nemotron a interpretar el objetivo mediante el endpoint alojado, el usuario activa `--supervisor-nvidia` de forma explícita. Esa llamada recibe la instrucción y los nombres/tipos/cardinalidades/fracciones ausentes de las columnas; no recibe filas ni valores. El tipo y la columna devueltos se validan contra el CSV antes de continuar. Este modo procesa parte del contexto fuera del equipo.

Las etapas LangGraph son interpretación → entrenamiento → auditorías. La ruta autónoma CSV usa seis roles de trabajo: Científico de datos, Ingeniero ML, Bug Hunter, Adversarial Agent, Evaluador de modelos y Revisor de código. Tras el entrenamiento, las cuatro auditorías son tareas independientes; el scheduler admite hasta cuatro tareas simultáneas y usa dos por defecto. Registra solapamiento real, no solo el tamaño del lote. El Evaluador recalcula métricas de holdout y CV, verifica el ganador, la disjunción train/test, las estadísticas aprendidas dentro del pipeline, el estado JSON, los metadatos AST de `reproducir.py` y los pins exactos de `requirements.txt`. Comprueba hashes sin deserializar Joblib. El Revisor inspecciona el script por AST, no lo ejecuta.

## Flujo y prevención de fuga

1. El lector existente confina el CSV al proyecto, rechaza encabezados repetidos y aplica sus límites de bytes y filas. El laboratorio añade un máximo de 20 000 filas de ajuste.
2. El perfil identifica tipos, faltantes, duplicados, cardinalidad, posibles identificadores, constantes, estadísticas numéricas e indicios IQR. No enumera filas del dataset en el informe.
3. El usuario selecciona el objetivo. Los objetivos numéricos con pocas categorías requieren confirmación. Un objetivo inválido o con pocas observaciones no produce un modelo.
4. El conjunto se divide en train y holdout. La selección supervisada de columnas y las reglas calculadas por datos se determinan usando train. Imputación por mediana, `MinMaxScaler(clip=True)`, imputación categórica por moda y `OneHotEncoder` están dentro de Scikit-learn Pipeline; CV vuelve a ajustarlos en cada fold. El escalador limita predicciones fuera del rango numérico observado en el train/fold.
5. Los candidatos se filtran según tamaño y dimensión estimada y se limitan al presupuesto. El criterio de selección usa F1 macro para clasificación y MAE para regresión sobre CV en train.
6. El modelo seleccionado se ajusta en train. Accuracy, precision, recall, F1, matriz de confusión y AUC cuando sea válida se calculan en holdout para clasificación. MAE, MSE, RMSE y R² se calculan en holdout para regresión.
7. Bug Hunter y Adversarial Agent corren como tareas LangGraph independientes autorizadas, dependientes del entrenamiento. El primero audita calidad y fuga. El segundo reporta por separado: (a) ruido gaussiano reproducible con sigma igual a 0.05 desviaciones estándar de train y (b) sustituciones de hasta 5% de filas del holdout con extremos univariados de mediana ±10 IQR de train en cada dirección. Registra score antes/después, delta, columna y valores de perturbación. En clasificación usa F1 macro; en regresión usa R². Los avisos usan caída absoluta ≥0.10 y severidad alta ≥0.25; son umbrales heurísticos, no pruebas estadísticas. El Evaluador vuelve a calcular métricas y selección y verifica integridad; el Revisor inspecciona el código estáticamente. No es una evaluación de ataques adaptativos completa.

El holdout no selecciona modelos. Una validación aleatoria no basta para series temporales, datos agrupados o inferencia causal; esos escenarios requieren cortes específicos antes de interpretar las métricas.

## Candidatos disponibles

| Tipo | Candidatos base | Candidatos condicionados |
| --- | --- | --- |
| Clasificación | Regresión logística, árbol, Random Forest, Extra Trees y variantes acotadas de árbol/bosque | KNN hasta 5 000 filas y 256 dimensiones; MLP hasta 2 000 filas y 128 dimensiones; Gradient Boosting ajusta su configuración al tamaño/dimensión |
| Regresión | Regresión lineal, Ridge, Lasso, árbol, Random Forest y Extra Trees | KNN hasta 5 000 filas y 256 dimensiones; MLP hasta 2 000 filas y 128 dimensiones; Gradient Boosting ajusta su configuración al tamaño/dimensión |

El presupuesto puede omitir candidatos. Optuna no está instalado ni es necesario en este alcance; se comparan configuraciones limitadas y reproducibles.

## Archivos de salida

Cada directorio privado del experimento contiene:

- resultado.json: tareas del flujo, resultados estructurados y verificaciones.
- informe_csv.json: perfil del dataset, tipo de problema y motivos, preprocesamiento, candidatos, métricas holdout, auditorías y limitaciones.
- informe_csv.md: lectura humana en español con comparación, métricas, hallazgos y conclusión basada en resultados reales.
- modelo.json: formato nexus-modelo-tabular-json-v1, preprocesamiento ajustado, estado del estimador, semilla, versiones, hash del dataset y métricas.
- modelo.joblib: pipeline de scikit-learn ajustado con permisos 0600.
- reproducir.py y requirements.txt: código y versiones fijadas para repetir la selección CV y el holdout; el script verifica el hash del CSV y no usa red.
- comparacion_modelos.png, auditoria.json, decisiones_agentes.json, configuracion_experimento.json y tiempos_ejecucion.json.
- manifiesto_sha256.json: SHA-256 del conjunto exacto de archivos publicados, excepto del manifiesto mismo.
- tiempos_ejecucion.json registra duración por tarea y candidato, concurrencia máxima simultánea, CPU lógico, tamaño profundo del DataFrame y RSS máximo del proceso.

`modelo.json` es data-only y no es cargable todavía por NEXUS. `modelo.joblib` usa serialización ejecutable: cargue solo el artefacto de confianza creado por su propia ejecución y nunca un archivo externo desconocido. La fuente reproducible se genera desde una plantilla fija, se limita a leer un CSV confinado y producir métricas por stdout; el flujo de NEXUS no la ejecuta. Los artefactos de trabajo se guardan con permisos privados; la carpeta publicada también tiene permisos restringidos. El JSON puede contener categorías y parámetros ajustados; para KNN también contiene vectores transformados de entrenamiento y sus etiquetas. Revise el contenido antes de compartirlo.

No se instalaron dependencias adicionales. El formato JSON conserva estado aprendido sin deserializar objetos arbitrarios.

## Verificación

```bash
.venv/bin/python -m pytest -q tests/test_laboratorio_csv.py
.venv/bin/python -m ruff check nexus_ml_lab tests
.venv/bin/python -m mypy nexus_ml_lab
```

Las pruebas usan datasets sintéticos locales, comparan la reproducción con el entrenamiento y no requieren NVIDIA, Optuna ni descargas. La métrica RSS es el máximo del proceso desde su inicio, no el consumo aislado de un experimento. La semilla y el límite de un hilo estabilizan la ejecución en el mismo entorno; no garantizan identidad binaria entre versiones de bibliotecas, BLAS, CPU o sistemas operativos.
