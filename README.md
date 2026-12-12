# NEXUS ML LAB — CSV Engine v1.0

Motor multiagente local para proyectos de Machine Learning tabular. LangGraph conserva el control del flujo, las herramientas tienen permisos y contratos Pydantic, y el Verifier comprueba las salidas. El modo offline es determinista. Nemotron es opcional y solo se contacta al usar `--supervisor-nvidia`.

## Requisitos

- Python 3.14 y el entorno `.venv` del proyecto.
- Dependencias existentes descritas en `pyproject.toml`.
- Para la modalidad Nemotron: configuración local de `NVIDIA_API_KEY`; nunca se incluye en el repositorio.

No se descargan modelos ni se instalan paquetes adicionales para el motor CSV.

## Iniciar un proyecto CSV

Proporciona un CSV y una instrucción:

```bash
.venv/bin/python -m nexus_ml_lab proyecto-csv --raiz . \
  --csv caso_prueba_01/estudiantes.csv \
  --instruccion caso_prueba_01/objetivo.txt
```

NEXUS perfila el dataset, interpreta el objetivo, planifica las tareas, compara candidatos con validación cruzada, reserva un holdout, ejecuta auditorías independientes y genera una entrega solo si el evaluador y el revisor de código la aprueban. Las tareas independientes de auditoría pueden correr concurrentemente; el entrenamiento mantiene un hilo numérico interno.

Si el problema es ambiguo, la ejecución se detiene y registra los motivos. Se puede dar una columna o tipo explícitos:

```bash
.venv/bin/python -m nexus_ml_lab proyecto-csv --raiz . \
  --csv datos/ejemplo.csv --instruccion instrucciones/objetivo.txt \
  --columna-objetivo etiqueta --confirmar-problema clasificacion_binaria \
  --presupuesto-experimentos 8 --presupuesto-segundos 60 --semilla 42 \
  --max-agentes-concurrentes 2
```

La instrucción y los metadatos de columnas se quedan locales por defecto. Si el usuario activa `--supervisor-nvidia`, Nemotron recibe la instrucción y metadatos estructurales para planificar; también puede recibir resúmenes de resultados al cerrar. No se envían filas CSV, valores de celdas ni credenciales. NVIDIA procesa externamente lo que recibe y esa modalidad no es completamente local.

## Entrega e inferencia

Una combinación de huella del dataset, instrucción, objetivo, semilla y presupuesto de experimentos determina el identificador de proyecto. NEXUS publica una sola entrega en:

```text
<directorio-del-csv>/resultados/<id-proyecto>/entrega_final/
```

La publicación se prepara en una carpeta temporal y aparece mediante renombrado atómico después de verificarse. Una repetición idéntica no reemplaza la entrega existente. Las ejecuciones internas quedan en `.nexus_ml_lab/experimentos/<id-ejecucion>/` y las entregas históricas se conservan.

La entrega contiene `modelo_final.joblib`, `reproducir.py`, `predecir.py`, `informe_final.md`, `auditoria_final.json`, `metricas.json`, `configuracion.json`, `decisiones_agentes.json`, `tiempos_ejecucion.json`, `comparacion_modelos.png`, `requirements.txt`, `manifiesto_sha256.json` y `README.md`.

Ejecuta predicciones con el lanzador de la entrega:

```bash
.venv/bin/python -m nexus_ml_lab predecir-csv --raiz . \
  --artefactos caso_prueba_01/resultados/<id-proyecto>/entrega_final \
  --csv datos/nuevos.csv --salida resultados/predicciones.csv
```

O desde la carpeta de entrega:

```bash
.venv/bin/python caso_prueba_01/resultados/<id-proyecto>/entrega_final/predecir.py \
  --csv datos/nuevos.csv --salida resultados/predicciones.csv
```

El predictor comprueba la integridad del manifiesto, auditorías, identidad del proyecto y hashes antes de cargar el pipeline. Valida columnas requeridas y valores numéricos, permite valores ausentes y categorías desconocidas, ignora columnas extra e informa las probabilidades cuando el clasificador las expone. El CSV de predicciones solo contiene el número de fila, la predicción y probabilidades; no copia datos originales. No sobrescribe salidas existentes.

Joblib puede ejecutar código durante la deserialización. No reemplaces artefactos de una entrega ni cargues modelos Joblib/Pickle de terceros en este flujo. El manifiesto protege integridad frente a daños o modificaciones accidentales; no es una firma digital contra un atacante que pueda modificar todos los archivos.

Reproduce el pipeline y las métricas registradas:

```bash
.venv/bin/python caso_prueba_01/resultados/<id-proyecto>/entrega_final/reproducir.py \
  --csv caso_prueba_01/estudiantes.csv
```

El script comprueba SHA-256 del dataset y usa las versiones fijadas en `requirements.txt`. La reproducibilidad numérica se compara con tolerancia; los hashes de artefactos son una verificación separada.

## Alcance del motor CSV

Soporta clasificación binaria y multiclase, y regresión lineal/no lineal. El catálogo acotado incluye regresión lineal, logística, Ridge, Lasso, árboles, Random Forest, Extra Trees, Gradient Boosting, KNN y MLP en datasets pequeños. `--presupuesto-experimentos` limita cuántas configuraciones deterministas se comparan; no se instala Optuna. SVM e HistGradientBoosting no están incluidos todavía.

Imputación, escalado y codificación se ajustan dentro de pipelines en cada fold. La selección usa solo CV dentro de train; el holdout queda reservado para evaluación. El informe también presenta un baseline Scikit-learn medido sobre los mismos datos y métricas; esa comparación no elige el ganador ni demuestra superioridad general de NEXUS.

Si NEXUS detecta columnas temporales o identificadores de entidad repetidos, el entrenamiento se bloquea y explica que la partición aleatoria no es segura. Este corte v1.0 todavía no implementa validación temporal ni partición agrupada; no se publica un modelo para esos casos.

## NVIDIA Nemotron opcional

La configuración alojada se mantiene desactivada por defecto. Consulta [documentacion/arquitectura_llm.md](documentacion/arquitectura_llm.md) para endpoint, variables de entorno, privacidad y pruebas. La clave se configura en `.env` con permisos privados y no se imprime en la terminal. Una prueba real contra NVIDIA requiere autorización explícita y clave configurada; las pruebas offline usan un proveedor simulado.

## CLI adicional

```bash
.venv/bin/python -m nexus_ml_lab agentes --solo-funcionales
.venv/bin/python -m nexus_ml_lab laboratorio-csv --raiz . --csv datos/ejemplo.csv \
  --columna-objetivo etiqueta --presupuesto-experimentos 5 --semilla 42
.venv/bin/python -m nexus_ml_lab auditar-codigo --raiz .
.venv/bin/python -m nexus_ml_lab investigar "validación de modelos" --raiz . \
  --fuente documentacion/arquitectura_llm.md
```

Los 18 perfiles de agente están en `nexus_ml_lab/agentes/*/AGENTE.md`. Su estado funcional se limita a las herramientas concretas registradas y probadas en `nexus_ml_lab/agentes/ejecutor` y a las pruebas automatizadas; no representa cobertura total de cada disciplina.

## Seguridad y límites medidos

- El LLM no ejecuta texto, comandos ni código. Puede proponer exclusivamente herramientas registradas; las solicitudes pasan por validación tipada, referencias autorizadas y permisos del agente.
- Las rutas de entrada y salida deben permanecer bajo `--raiz`; CSV tiene límites configurados de bytes, columnas y filas. El entrenamiento tiene un límite de 20 000 filas.
- El grafo puede ejecutar hasta dos agentes concurrentes. Los estimadores usan un hilo interno. El tiempo máximo de cada manejador se comprueba al finalizar y el entrenamiento comprueba su presupuesto entre candidatos; Python no termina una rutina nativa larga a mitad ni impone una cuota dura de memoria por experimento.
- Los tiempos y RSS registrados son observaciones del proceso; RSS pico no es consumo aislado de una tarea. Las pruebas no afirman una mejora de rendimiento frente a Scikit-learn convencional.
- Los informes incluyen advertencias de convergencia de los modelos cuando ocurren. Una advertencia no se convierte en una aprobación implícita.

## Pruebas y calidad

```bash
PYTHONPATH=. .venv/bin/pytest -q
.venv/bin/ruff check nexus_ml_lab tests
PYTHONPATH=. .venv/bin/mypy nexus_ml_lab
```

Las pruebas normales son offline. La prueba viva de NVIDIA queda omitida a menos que se configure clave y autorización específica. No se modifica Python global.

Para el diseño del resto del sistema multiagente, consulta [documentacion/arquitectura_llm.md](documentacion/arquitectura_llm.md). La investigación previa de motores locales está en [documentacion/investigacion_motores_llm_locales.md](documentacion/investigacion_motores_llm_locales.md). La medición reproducible de concurrencia del CSV Engine está en [documentacion/benchmark_csv_engine_v1.md](documentacion/benchmark_csv_engine_v1.md).
Para el contrato de datos, la entrega única, reproducción e inferencia CSV, consulta [documentacion/arquitectura_csv_engine_v1.md](documentacion/arquitectura_csv_engine_v1.md).
