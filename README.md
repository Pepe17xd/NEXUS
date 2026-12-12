# NEXUS ML LAB

NEXUS ML LAB v0.3 es un laboratorio multiagente de Machine Learning coordinado con LangGraph. El flujo es Planner → Executor → Verifier: el planificador determinista funciona sin red; si se activa NVIDIA, Nemotron propone tareas estructuradas y NEXUS valida cada agente, herramienta, parámetro, permiso y dependencia antes de ejecutarla. El verificador es código local independiente del LLM.

## Requisitos e instalación

El proyecto requiere Python 3.14 o posterior. Utiliza las dependencias declaradas en `pyproject.toml` y `requirements/`; `httpx` y `Pillow` son dependencias directas del proyecto. No se necesitan SDKs de NVIDIA/OpenAI, modelos descargados ni dependencias de inferencia adicionales. Pillow se usa para verificar corpus de imágenes. En el entorno de desarrollo original Pillow ya estaba instalado, por lo que no fue necesario instalarlo.

La CLI usa `argparse` de la biblioteca estándar y puede invocarse desde el directorio del proyecto sin instalación editable.

## Inicio rápido

```bash
.venv/bin/python -m nexus_ml_lab agentes
.venv/bin/python -m nexus_ml_lab investigar "validación de modelos" --raiz . --fuente documentacion/arquitectura_llm.md
.venv/bin/python -m nexus_ml_lab auditar-codigo --raiz .
.venv/bin/python -m nexus_ml_lab ejecutar "Audita código y datos" \
  --raiz . --csv datos/ejemplo.csv --columna-objetivo etiqueta --columna-grupo region
```

Las ejecuciones guardan `.nexus_ml_lab/experimentos/<id>/resultado.json`; la bitácora de metadatos queda en `.nexus_ml_lab/logs/operaciones.jsonl`. NEXUS crea estas rutas con permisos privados cuando el sistema lo permite.

Para iniciar un proyecto con una instrucción en español y un CSV:

```bash
.venv/bin/python -m nexus_ml_lab proyecto-csv --raiz . \
  --csv caso_prueba_01/estudiantes.csv --instruccion caso_prueba_01/objetivo.txt
```

El plan local propone el objetivo a partir de coincidencias explicables con los nombres de columnas y sus perfiles. Si la decisión es ambigua, detiene el entrenamiento. Las entregas aparecen en `<carpeta-del-csv>/resultados/<id>/`.

## Uso de NEXUS ML LAB

### Laboratorio CSV v0.3

El nuevo comando procesa un CSV dentro del proyecto, genera perfil estructural y ejecuta un pipeline supervisado. Ejemplo:

```bash
.venv/bin/python -m nexus_ml_lab laboratorio-csv --raiz . --csv datos/ejemplo.csv \
  --columna-objetivo etiqueta --presupuesto-experimentos 5 --semilla 42
```

Si el objetivo numérico tiene pocas categorías, NEXUS deja el entrenamiento pendiente y muestra los motivos. Confirma después con el tipo explícito: clasificacion_multiclase o regresion. El comando es local y no envía el CSV ni las métricas a NVIDIA.

Cada ejecución deja el informe en español (Markdown y JSON) y el estado JSON del mejor modelo en el directorio privado del experimento. Bug Hunter y Adversarial Agent corren como tareas LangGraph separadas, con permisos propios y evidencia independiente.

`proyecto-csv` añade interpretación del objetivo, comparación CV, verificación independiente del ganador y del holdout, revisión AST del código generado y concurrencia acotada medida durante la ejecución. La salida contiene el pipeline entrenado `modelo.joblib`, estado no ejecutable `modelo.json`, `reproducir.py`, `requirements.txt`, informes, auditoría, decisiones, tiempos y gráfico comparativo. `manifiesto_sha256.json` verifica los hashes de todos los archivos publicados salvo el propio manifiesto. El entrenador y el reproducidor limitan BLAS/OpenMP a un hilo y registran `threadpoolctl`. Joblib es ejecutable: cargue solo el artefacto creado por su propia ejecución de NEXUS y no cargue archivos externos. El evaluador no deserializa joblib; compara el hash y el estado data-only con el modelo en memoria. El script reproducible se genera desde una plantilla fija y se revisa sin ejecutarlo dentro del flujo.

### Integrar Nemotron

La API alojada se mantiene desactivada de forma predeterminada. Para habilitarla, copie `.env.example` a `.env`, dé permisos privados y complete `NVIDIA_API_KEY` localmente. El endpoint queda fijado en el código a `https://integrate.api.nvidia.com/v1`; el modelo predeterminado es `nvidia/nemotron-3-ultra-550b-a55b`.

```bash
cp .env.example .env
chmod 600 .env
$EDITOR .env
.venv/bin/python -m nexus_ml_lab ejecutar "Audita código" --raiz .
```

Al activar NVIDIA, NEXUS informa antes de la inferencia que el objetivo y metadatos de tareas se procesarán externamente. El adaptador no envía cuerpos de documentos o CSV; sí envía los esquemas públicos de herramientas para que Nemotron pueda proponer tareas. La clave solo se envía en la cabecera de autenticación y no se cambia a otro proveedor si NVIDIA falla. Consulta [documentacion/arquitectura_llm.md](documentacion/arquitectura_llm.md) para el flujo, las variables de entorno, el tratamiento de datos y las pruebas opcionales.

El flujo autónomo CSV permanece offline por defecto aunque NVIDIA esté configurado. Solo `--supervisor-nvidia` activa la interpretación Nemotron tras autorización humana; envía la instrucción y metadatos de columnas (tipo, cardinalidad y faltantes), nunca las filas ni sus valores.

## Agentes funcionales y alcance

Cada agente tiene ficha en `nexus_ml_lab/agentes/*/AGENTE.md`, contratos, herramientas permitidas y pruebas. “Funcional” describe el alcance implementado y probado, no una cobertura completa de toda la disciplina.

- **Investigador científico:** busca frases y evidencia por archivo/línea en documentos Markdown, texto y RST del proyecto. No hace búsquedas web ni afirma revisar literatura externa.
- **Científico de datos:** perfila estructura, tipos, faltantes, constantes y duplicados; en el flujo autónomo propone objetivo con evidencia o se detiene ante ambigüedad.
- **Ingeniero ML:** mantiene el baseline y el laboratorio CSV con variables numéricas y categóricas, validación cruzada, métricas holdout, pipeline ajustado y fuente reproducible.
- **Deep Learning:** ejecuta un MLP tabular de dos capas ocultas en CPU. No requiere ni representa PyTorch, GPU o entrenamiento profundo a gran escala.
- **Computer Vision:** revisa integridad, decodificación, dimensiones y modos de color de imágenes. No clasifica, detecta, genera imágenes ni hace OCR.
- **NLP:** evalúa clasificación textual con TF-IDF y LogisticRegression, sin mostrar el texto de los ejemplos.
- **Reinforcement Learning:** entrena Q-learning en un GridWorld determinista interno; no ejecuta simuladores externos.
- **Series temporales:** compara regresión univariada basada en rezagos con baseline de último valor y corte cronológico.
- **Aprendizaje no supervisado:** explora KMeans con selección silhouette acotada sobre variables numéricas.
- **Optimización:** busca cuatro valores de regularización para LogisticRegression con tres folds.
- **Bug Hunter:** analiza estáticamente Python y manifiestos y audita el CSV del laboratorio en una tarea independiente, con evidencia de calidad y fuga; nunca ejecuta código.
- **Adversarial Agent:** examina fuga, diferencias entre grupos, brecha train/test y perturbación gaussiana acotada sobre el modelo. No establece causalidad ni generaliza esa prueba limitada como robustez completa.
- **Evaluador de modelos:** compara referencias con Dummy y, en el flujo autónomo CSV, recalcula métricas, verifica separación, selección CV y hashes de artefactos.
- **Revisor de código:** revisa mantenibilidad mediante AST; también comprueba permisos e importaciones del script reproducible sin ejecutarlo.
- **Orquestador, Planificador, Ejecutor y Verificador:** crean el experimento, elaboran/validan tareas, invocan la lista permitida de herramientas y verifican resultados, respectivamente.

El plan local reconoce intenciones explícitas en español y pide los argumentos que falten. Con NVIDIA activo, Nemotron puede elegir cualquier capacidad expuesta por el registro cerrado; el supervisor no puede inventar herramientas, elevar permisos ni cambiar las rutas indicadas por el usuario.

## Seguridad y límites

- No se ejecuta código generado por LLM, shell, subprocess ni notebooks. Las solicitudes de herramientas pasan por contratos Pydantic, registro allowlist y permisos por agente.
- Las rutas de herramientas locales deben permanecer dentro de `--raiz`. Se excluyen credenciales, entornos virtuales y zonas privadas; los agentes tienen límites de entrada, presupuestos de tiempo y ejecuciones por tarea. Los límites de tiempo de herramientas síncronas se revisan al terminar, por lo que no detienen a mitad una rutina larga.
- El scheduler admite hasta dos agentes concurrentes; el entrenamiento limita los hilos de CPU, filas y candidatos. Python no impone una cuota rígida de memoria por tarea en esta configuración.
- Las tareas dependientes esperan la verificación de sus predecesoras. Una dependencia fallida se marca como no disponible y no ejecuta su herramienta.
- Los reintentos y planes se limitan por configuración. Las entradas de auditoría registran identidad de herramienta, estado, duración y metadatos LLM, no argumentos, prompts ni credenciales.
- El registro admite herramientas que requieren aprobación humana; las herramientas actuales no realizan acciones externas o destructivas.
- La API alojada de NVIDIA es externa y **NEXUS no es completamente local cuando se activa**. Revise el aviso y los campos enviados en la documentación de arquitectura antes de usar datos sensibles.
- La lectura respeta los límites existentes de bytes y filas; el laboratorio limita el ajuste a 20 000 filas. El informe conserva hash del CSV, semilla y versiones de bibliotecas.
- No se instaló Optuna ni paquetes adicionales: se reutilizan las dependencias presentes. NEXUS aún no incluye un comando de inferencia para cargar modelos entregados.

## Pruebas y calidad

```bash
.venv/bin/python -m pytest
.venv/bin/python -m ruff check nexus_ml_lab tests
.venv/bin/python -m mypy nexus_ml_lab
```

Las pruebas normales son offline y usan `httpx.MockTransport`; no necesitan una clave NVIDIA. La prueba viva se omite por defecto y requiere una clave configurada y la variable de autorización `NEXUS_EJECUTAR_PRUEBAS_NVIDIA=1`. Su comando está documentado en [documentacion/arquitectura_llm.md](documentacion/arquitectura_llm.md).

## Ampliar NEXUS

1. Añade o actualiza una ficha `AGENTE.md` en español con contrato, permisos, límites y pruebas.
2. Implementa una función concreta con límites deterministas y salida `ResultadoAgente`.
3. Registra un permiso específico y un esquema Pydantic en `agentes/ejecutor`.
4. Añade evidencia automatizada antes de marcar la capacidad funcional en `catalogo.py`.
5. Expón la capacidad al planificador local o al registro de Nemotron sin permitir rutas ni parámetros que el usuario no haya autorizado.
