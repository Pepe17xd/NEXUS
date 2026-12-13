# NEXUS ML LAB — Beta 1.0

NEXUS ML LAB es un laboratorio de Machine Learning tabular con un flujo Planner–Executor–Verifier en LangGraph. Recibe una instrucción y un CSV, perfila los datos, propone o confirma el objetivo, compara modelos con herramientas locales, somete resultados a auditorías y publica una entrega reproducible cuando supera las verificaciones configuradas.

La versión del paquete es `1.0.0b1` (Beta 1.0, formato PEP 440). La ruta CSV funciona sin llamar a un proveedor LLM. NVIDIA Nemotron es una supervisión externa opcional que se activa explícitamente.

## Visión y alcance

El proyecto busca facilitar experimentos tabulares reproducibles con decisiones verificables, permisos mínimos y resultados basados en cálculos ejecutados. Esta beta se concentra en el motor local y su CLI; no incluye interfaz web, servicio HTTP, autenticación de usuarios ni despliegue AWS.

## Arquitectura

```mermaid
flowchart LR
    U[Instrucción + CSV] --> P[Perfil local de datos]
    P --> S{Supervisor}
    S -->|predeterminado| O[Planificador local determinista]
    S -->|opt-in| N[NVIDIA Nemotron: propuesta tipada]
    O --> G[LangGraph]
    N --> V[Validación Pydantic + allowlist]
    V --> G
    G --> E[Ejecutor local con permisos]
    E --> M[Pipeline y experimentos Scikit-learn]
    M --> A[Bug Hunter + Adversarial + Evaluador + Revisor]
    A --> Q[Verifier]
    Q -->|verificado| D[Entrega atómica + reproducción + inferencia]
```

LangGraph controla estados, dependencias, reintentos limitados y verificación. Las herramientas tienen contratos tipados y una allowlist; el modelo no ejecuta comandos ni código y no amplía permisos. El entrenamiento, las métricas y las auditorías son operaciones deterministas locales. Un LLM puede proponer una interpretación o un plan, pero no inventa métricas.

## Agentes y capacidades

La ruta autónoma `proyecto-csv` utiliza seis roles de trabajo: **Científico de datos**, **Ingeniero ML**, **Bug Hunter**, **Adversarial Agent**, **Evaluador de modelos** y **Revisor de código**. Orquestador, Planificador, Ejecutor y Verificador son componentes de control del flujo.

El catálogo contiene 18 perfiles y el CLI los lista como `funcional` cuando tienen una herramienta ejecutable registrada. Ese estado significa que existe una capacidad acotada y comprobable; no significa cobertura completa de la especialidad, un agente LLM autónomo ni que participe en el flujo CSV. NLP, Computer Vision, Reinforcement Learning, series temporales y otras herramientas se mantienen como utilidades de alcance limitado, no como sistemas expertos completos.

## Motor CSV

El modo autónomo acepta una instrucción y un CSV sin que el usuario tenga que escoger algoritmo o hiperparámetros. Si el objetivo o el tipo de problema no se pueden determinar con suficiente evidencia, se detiene y solicita una columna o confirmación explícita.

Capacidades implementadas:

- Clasificación binaria y multiclase; regresión lineal y no lineal.
- Perfilado de tipos, faltantes, duplicados, cardinalidad, constantes, posibles IDs y anomalías simples.
- Imputación, escalado y codificación dentro de `Pipeline`; selección y ajuste solo con train y validación cruzada.
- Candidatos acotados según tamaño/dimensiones y presupuesto: regresión logística, regresión lineal, Ridge/Lasso (regresión), árbol, Random Forest, Extra Trees, Gradient Boosting, KNN y MLP para conjuntos acotados.
- Selección por validación cruzada en train; holdout separado para evaluación. Clasificación informa métricas por clase, matriz de confusión y AUC cuando corresponde. Regresión informa MAE, MSE, RMSE y R².
- Evaluador independiente que recalcula resultados y verifica particiones, pipeline, artefactos y correspondencia entre código/configuración/métricas. Bug Hunter y Adversarial Agent presentan hallazgos y evidencias.
- Entrega única con manifiesto SHA-256, configuración, decisiones, tiempos, informe, código de reproducción, modelo y predictor CSV.

No se implementan Optuna, SVM ni HistGradientBoosting en este catálogo. Las estrategias generales de partición son aleatorias; cuando se detecta una estructura temporal o agrupada que la vuelve insegura, el ajuste se bloquea. Esta versión no incorpora partición temporal o por grupo.

## Tecnologías

Python 3.14 o superior, LangGraph, LangChain Core, Pydantic, `httpx`, NumPy, Pandas, Scikit-learn, Matplotlib y `threadpoolctl`. Pytest, Ruff y Mypy están en el grupo de desarrollo. Las dependencias y el punto de entrada del paquete están declarados en `pyproject.toml`.

## Instalación

En Arch Linux, crea el entorno virtual con el Python disponible y no instales paquetes en el Python global:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

En otros sistemas, utiliza Python 3.14 o posterior y el equivalente de activación de un entorno virtual. Windows no forma parte de la plataforma validada en esta beta. El comando anterior instala las dependencias declaradas por el proyecto dentro de `.venv`.

Comprueba la CLI:

```bash
.venv/bin/python -m nexus_ml_lab --help
.venv/bin/python -m nexus_ml_lab proyecto-csv --help
.venv/bin/python -m nexus_ml_lab predecir-csv --help
```

## Ejecutar el ejemplo offline

`ejemplos/clientes_demo.csv`, `ejemplos/objetivo_demo.txt` y `ejemplos/nuevos_clientes_demo.csv` son fixtures sintéticos públicos para documentación; no contienen datos reales ni resultados de los casos locales.

```bash
.venv/bin/python -m nexus_ml_lab proyecto-csv --raiz . \
  --csv ejemplos/clientes_demo.csv \
  --instruccion ejemplos/objetivo_demo.txt \
  --presupuesto-experimentos 5 --presupuesto-segundos 180 \
  --max-agentes-concurrentes 2 --semilla 42
```

El modo predeterminado es offline y no contacta NVIDIA aunque haya una clave configurada. La entrega se escribe en `ejemplos/resultados/<id-proyecto>/entrega_final/`; los experimentos intermedios se conservan bajo `.nexus_ml_lab/experimentos/`. Estos datos y artefactos locales están excluidos de Git.

## Configurar NVIDIA Nemotron (opcional)

Nemotron se conecta al servicio alojado de NVIDIA; esta modalidad **no es completamente local**. La configuración se mantiene deshabilitada por defecto. Al habilitarla, NEXUS envía la instrucción y metadatos estructurales autorizados —como nombres y tipos de columnas— a NVIDIA. No envía filas ni valores de celdas. El proveedor externo procesa la solicitud según sus propias condiciones.

Prepara una configuración privada desde la plantilla sin credenciales:

```bash
cp .env.example .env
chmod 600 .env
$EDITOR .env
```

En `.env`, habilita `NEXUS_LLM_PROVIDER=nvidia` y configura `NVIDIA_API_KEY` localmente. La plantilla deja la clave vacía y el proveedor desactivado. Modelo configurado: `nvidia/nemotron-3-ultra-550b-a55b`; endpoint fijado en el adaptador: `https://integrate.api.nvidia.com/v1`. No pegues claves en el README, informes, Git ni la conversación.

Para autorizar el uso de Nemotron en una ejecución CSV concreta, añade `--supervisor-nvidia`:

```bash
.venv/bin/python -m nexus_ml_lab proyecto-csv --raiz . \
  --csv ejemplos/clientes_demo.csv \
  --instruccion ejemplos/objetivo_demo.txt \
  --presupuesto-experimentos 5 --presupuesto-segundos 180 \
  --max-agentes-concurrentes 2 --semilla 42 --supervisor-nvidia
```

La CLI muestra un aviso antes del envío. Si la solicitud NVIDIA falla, el modo supervisado no cambia silenciosamente al planificador offline. Las pruebas automatizadas usan transporte HTTP simulado; la prueba viva es optativa, requiere autorización y puede consumir cuota.

## Predicción sobre nuevos CSV

Después de completar un proyecto, sustituye `<id-proyecto>` por el identificador mostrado en el informe y proporciona un CSV que contenga las columnas predictoras requeridas:

```bash
.venv/bin/python -m nexus_ml_lab predecir-csv --raiz . \
  --artefactos ejemplos/resultados/<id-proyecto>/entrega_final \
  --csv ejemplos/nuevos_clientes_demo.csv \
  --salida ejemplos/resultados/predicciones_demo.csv
```

El predictor verifica el manifiesto y las auditorías antes de cargar el artefacto; acepta faltantes y categorías no observadas, ignora columnas adicionales e incluye probabilidades cuando están disponibles. No sobrescribe una salida existente. Joblib puede ejecutar código al deserializar: no uses modelos Joblib/Pickle de fuentes desconocidas. El manifiesto comprueba integridad, no autenticidad criptográfica frente a quien pueda sustituir también el manifiesto.

## Estructura del repositorio

```text
nexus_ml_lab/       Paquete, CLI, contratos, seguridad, adaptador y herramientas
tests/              Pruebas offline, sintéticas y una prueba NVIDIA optativa
ejemplos/           CSV sintéticos mínimos para documentación y predicción
documentacion/      Arquitectura, configuración, límites y notas históricas
requirements/       Listas auxiliares de dependencias
pyproject.toml       Metadatos, dependencias, CLI y configuración de calidad
.env.example        Plantilla sin secretos
```

Los directorios `caso_prueba_01/`, `caso_prueba_02/`, resultados y datos privados tienen reglas de exclusión. Los archivos que ya estaban rastreados por Git requieren retirarse explícitamente del índice antes de publicar; `gitignore` no los desrastrea. No se ignoran globalmente extensiones como CSV, JSON o Markdown; los ejemplos sintéticos y las pruebas permanecen versionables.

## Pruebas y calidad

Las pruebas predeterminadas son offline; la prueba real NVIDIA está marcada `nvidia` y se omite salvo autorización/configuración explícitas.

```bash
PYTHONPATH=. .venv/bin/pytest -q
.venv/bin/ruff check nexus_ml_lab tests
PYTHONPATH=. .venv/bin/mypy nexus_ml_lab
git diff --check
```

## Limitaciones conocidas

- El presupuesto temporal del entrenamiento se comprueba entre candidatos y al terminar herramientas; no cancela una llamada nativa a mitad. No hay cuota dura de memoria por experimento ni aislamiento general de procesos.
- La partición temporal/grupal y la validación causal no están implementadas; el sistema bloquea casos detectados que no deben evaluarse con una partición aleatoria.
- Las pruebas adversariales son perturbaciones controladas con umbrales heurísticos; no constituyen una evaluación exhaustiva de ataques adaptativos o sesgo.
- No se ejecuta código Python generado por LLM. Las tareas usan herramientas deterministas y contratos autorizados.
- La integración alojada de NVIDIA requiere red y credencial; la suite de mocks no acredita disponibilidad futura del proveedor.
- Los 18 perfiles no equivalen a 18 especialistas autónomos completos; el flujo CSV utiliza seis roles de trabajo y otras herramientas tienen alcance acotado.
- Las pruebas y ejemplos no demuestran superioridad general frente a Scikit-learn ni rendimiento para datasets grandes.

## Beta 1.0 — cambios consolidados

- Motor CSV autónomo offline con planificación, ejecución y verificación LangGraph.
- Supervisión NVIDIA Nemotron opcional, desacoplada por adaptador y validada por contratos/allowlist.
- Pipelines reproducibles, selección acotada, holdout independiente, auditorías y entrega/inferencia verificadas.
- Protección de rutas, permisos por herramienta, registro saneado y exclusión de datos/resultados locales.
- Suite de pruebas offline y comandos de calidad documentados.

No forma parte de esta Beta la publicación automática, un commit/push, una interfaz web, APIs HTTP, AWS ni un runtime de modelos locales. Consulta [arquitectura del CSV Engine](documentacion/arquitectura_csv_engine_v1.md), [arquitectura LLM](documentacion/arquitectura_llm.md), [guía CSV](documentacion/laboratorio_csv.md) y [registro histórico de auditoría](documentacion/auditoria_fortalecimiento_v031.md) para el detalle técnico.
