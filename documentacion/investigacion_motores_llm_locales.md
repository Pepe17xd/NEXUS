# Investigación de arquitecturas LLM locales para NEXUS ML LAB

> **Documento histórico de investigación.** Describe el estado y las recomendaciones de la etapa previa a la integración NVIDIA; no representa la arquitectura actual ni afirma que NEXUS ejecute hoy un modelo local. Para el comportamiento vigente, consulte [arquitectura_llm.md](arquitectura_llm.md) y [arquitectura_csv_engine_v1.md](arquitectura_csv_engine_v1.md).

**Fecha de revisión:** 11 de diciembre de 2026  
**Alcance:** lectura del código y la documentación del NEXUS existente, y de las páginas públicas, estructura, documentación técnica, mecanismos de prueba y licencia visibles de los cinco repositorios indicados.  
**Estado:** investigación solamente. No se modificó código, no se instaló software, no se descargaron modelos ni se reutilizó código de terceros.

## Resumen ejecutivo

NEXUS ya cuenta con un núcleo útil para integrar un motor local: un flujo Planner–Executor–Verifier en LangGraph, intercambio tipado con Pydantic, catálogo que distingue agentes funcionales de perfiles preparados, herramientas deterministas con permisos por agente, rutas confinadas, informes con evidencia y auditorías reproducibles. Hoy no llama a ningún modelo: el planificador se basa en reglas, la investigación consulta archivos locales mediante coincidencia léxica y el ejecutor llama funciones registradas.

La recomendación es **añadir un límite de proveedor de inferencia local y conservar el flujo LangGraph existente**. El primer transporte puede ser HTTP contra un servidor local con interfaz OpenAI-compatible, usando el `httpx` ya instalado. La arquitectura no debe requerir ni activar un proveedor comercial; si no hay un servidor local disponible, las capacidades deterministas deben seguir funcionando y las tareas que requieran generación deben terminar como no disponibles, sin cambiar de ruta hacia la nube.

Los patrones con mayor valor para NEXUS son:

1. **local-coder:** comprobar de forma observable el uso real de herramientas y la salida del modelo; describir cada tarea mediante un contrato verificable; recomendar modelos según capacidades y memoria disponible, sin presentar una estimación como benchmark.
2. **LocalHarness:** una interfaz común para varios servidores locales, validación centralizada de permisos antes de cada herramienta y ayudantes con contexto y herramientas limitados.
3. **local-AI:** cliente de inferencia aislado, ciclo estructurado de llamadas a herramientas, selección por rol respaldada por benchmarks y separación clara del modo de edición de código con revisión humana.
4. **Munin:** conservar referencias de procedencia en la investigación y tratar evaluación, scorecards y reproducibilidad como entregables del agente.
5. **Open-Sable:** separar instrucciones, configuración y capacidades por agente y reducir el conjunto de esquemas de herramientas enviado a modelos pequeños. Sus numerosos modos autónomos, integraciones externas y fallback comercial no encajan con el alcance seguro/local inicial.

No recomendamos copiar código de ningún repositorio en esta fase. Cuatro repositorios muestran licencia permisiva, pero hay que verificar avisos, archivos y dependencias antes de reutilizar una implementación concreta. En `local-AI` no se identificó un archivo `LICENSE` en el listado raíz visible; no se debe reutilizar código hasta aclarar sus condiciones. La licencia del programa tampoco concede derechos sobre los pesos de los modelos: hay que revisar la licencia exacta de cada familia, versión, cuantización y distribución antes de incorporarlos.

## Método y límites de la revisión

Se revisaron las páginas y artefactos enlazados de los repositorios en GitHub, además de los módulos locales citados abajo. Los repositorios evolucionan: las características y licencias se describen según lo publicado y visible durante esta revisión. Las afirmaciones sobre cantidad de herramientas, capacidades o resultados de un proyecto se atribuyen a su documentación; no se ejecutaron esos cinco proyectos ni se verificaron sus benchmarks en este entorno.

El código existente se inspeccionó en modo de lectura. El entorno NEXUS informa Python 3.14.10 y declara dependencias en `pyproject.toml` y `requirements/`. En el `.venv` se comprobó `httpx 0.29.0`, LangGraph, LangChain Core y Pydantic. No están instalados los paquetes `ollama`, `openai`, `chromadb`, `sentence-transformers`, `transformers` ni `tokenizers`. No se instaló ninguno.

## Comparación arquitectónica

| Proyecto | Servidor/modelo local y llamada | Contexto, agentes y herramientas | Memoria y selección de modelo | Permisos, ejecución y verificación | Licencia visible |
|---|---|---|---|---|---|
| [local-coder](https://github.com/gmarland/local-coder) | TypeScript; usa Ollama y aísla el proveedor en `src/ollama.ts`. Realiza pruebas de inferencia y de llamadas estructuradas a herramientas. OpenCode ejecuta los roles de agente. | Configura varios roles de codificación con contratos de tarea compartidos. El proveedor construye variantes de contexto según el límite del modelo y la clase de hardware. | Catálogo versionado por rol, capacidad de tool calling, contexto, plataforma, memoria/disco y preferencia de velocidad/calidad. No se presenta como benchmark exhaustivo. No se aprecia una memoria conversacional/vectorial general en su flujo central; sí hay persistencia de configuración, propiedad de archivos y contratos. | Contrato versionado, verificación determinista de rutas/resultados y runner que acepta ejecutable más argumentos, sin shell. Probes de efecto observable y pruebas de flujo integral. | MIT. Revisar [LICENSE](https://github.com/gmarland/local-coder/blob/main/LICENSE). |
| [Open-Sable](https://github.com/IdeoaLabs/Open-Sable) | Python y varios componentes web/interfaz. Prioriza Ollama, pero documenta fallback a proveedores cloud; también soporta endpoints OpenAI-compatible como OpenWebUI. Convierte esquemas de herramientas a los formatos de proveedor. | Perfiles bajo `agents/<nombre>/`, con `soul.md`, `tools.json`, configuración y datos propios. El modelo solicita herramientas por esquemas y el agente encadena acciones. Documenta reducción progresiva de esquema/herramientas para modelos pequeños. | Memoria de trabajo, episódica y de largo plazo, con almacenamiento vectorial/consolidación según documentación. Describe modo low-VRAM y categorías por tamaño de modelo, pero no evidencia una recomendación rigurosa de encaje VRAM/RAM comparable con local-coder/LocalHarness. | Anuncia sandbox de proceso/Docker, controles de permisos y numerosas integraciones. La amplitud de funciones implica una superficie de riesgo grande; las comprobaciones estáticas de código generado no sustituyen aislamiento del sistema operativo. README presenta cifras de pruebas distintas (9/9 pruebas core y 518 passing en secciones distintas), por lo que esas cifras no deben tomarse como una única medida consistente. | MIT en [LICENSE](https://github.com/IdeoaLabs/Open-Sable/blob/master/LICENSE). |
| [Munin](https://github.com/elgetilab/munin) | Backend y frontend separados, con Docker Compose. No aloja ni selecciona el LLM: consume un endpoint HTTP OpenAI-compatible. Puede apuntar a un servidor vLLM, llama.cpp u Ollama gestionado aparte; también contempla un endpoint alojado, que NEXUS no habilitaría. | Agentes de retrieval/investigación, pipeline de artículos, herramientas MCP y persona/configuración compartida. El modelo debe tolerar tool calling para la investigación por etapas. | Qdrant para recuperación vectorial, Neo4j para relaciones/citas y corpus de artículos/documentos; esto es memoria de conocimiento indexado, no una memoria general de razonamiento. Requiere que el operador aprovisione la GPU/servicio; no calcula automáticamente qué modelo cabe. | Aislamiento de procesos por servicios, sandbox para ejecución Python, autenticación y registro de tareas. Publica scorecards y documentación que diferencia resultados reproducibles de resultados que requieren corpus/GPU de referencia. | Apache-2.0 en [LICENSE](https://github.com/elgetilab/munin/blob/main/LICENSE), con `NOTICE` también presente. |
| [local-AI](https://github.com/NicholasHat/local-AI) | Python + React/FastAPI; concentra acceso en el cliente Ollama y usa tool calls nativos en un ciclo acotado. Su README declara que la inferencia no sale de la máquina. | `agent.py` combina instrucciones de sistema, contexto temporal por ejecución, historial y esquemas de herramientas; repite llamadas hasta respuesta final con máximo de iteraciones. La selección de herramientas incluye herramientas integradas y skills de instrucciones. El flujo de edición vive aparte. | Historial persistente, búsqueda documental/RAG vectorial con Chroma, espacios/proyectos y catálogo de modelos. El proveedor puede recomendar por rol usando resultados medidos de benchmarks; esto es distinto de detectar automáticamente si el modelo cabe en hardware. | La mayoría de herramientas del chat corren en proceso y no tienen sandbox general. El editor opera en un Git worktree temporal y exige revisión humana para aplicar o descartar el diff. README describe 345 pruebas offline y pruebas e2e marcadas para modelo vivo; advierte que la e2e de edición aún no está cubierta. | No se identificó `LICENSE` en el listado raíz consultado. Tratamiento recomendado: **licencia no confirmada, no reutilizar código** hasta obtener confirmación del titular. |
| [LocalHarness](https://github.com/ahwurm/localharness) | Python; una capa OpenAI-compatible unifica vLLM, llama.cpp, Ollama y LM Studio. Maneja tool calls nativos y documenta fallback XML/Hermes para algunos modelos llama.cpp. Puede conectarse a un servicio existente o administrar arranque. | Instrucciones y agentes configurados en YAML; ayudantes nuevos reciben contexto fresco y herramientas acotadas. La arquitectura tiene un bucle de agente pequeño con plugins optativos y eventos. | Memoria local SQLite mediante plugin; eventos y registros permanecen en disco. Selección/arranque considera archivos del modelo, ventanas de contexto y encaje en VRAM/RAM, además de opciones de caché/quantización. La propia documentación diferencia validación viva por backend. | Puerta de permisos central, fail-closed, también para subagentes; separa ajustes de máquina de los ajustes del proyecto. Su modelo de amenazas aclara que plugins/código ejecutable pueden operar con privilegios del usuario y que algunos mecanismos no son sandbox absoluto. Cuenta con suite de pruebas, validación por backend y `SECURITY.md`. | MIT en [LICENSE](https://github.com/ahwurm/localharness/blob/main/LICENSE). |

### 1. local-coder: configuración orientada a capacidad comprobada

El mapa de repositorio separa ejecutable CLI, catálogo, detección de hardware, proveedor Ollama, recomendación, configuración de OpenCode, contratos, runner de validación, workflow, persistencia y pruebas. Esta separación muestra un límite importante: la lógica que recomienda roles y modelos no depende directamente del código que habla con Ollama.

Su prueba de aceptación va más allá de que el modelo devuelva texto: requiere respuesta utilizable, tool call estructurada con argumentos esperados, lectura/modificación/relectura de archivo temporal, delegación del orquestador y rechazo de evidencia fallida por el verificador. Para validar cambios, usa una tarea/contrato JSON común entre codificador y verificador, y exige concordancia entre estado del archivo y traza de verificación. Los comandos de validación se representan como argv y no como cadenas shell.

La recomendación de modelo es heurística basada en memoria RAM/unificada, VRAM NVIDIA, disco libre, roles soportados, límites de contexto, sistema operativo y versión del runtime. Los autores aclaran que el resultado es una recomendación y no la medición de toda combinación posible. Es un patrón útil para proponer candidatos; NEXUS debería validar el candidato al cargarlo y medirlo antes de darlo por apto. Fuentes: [README](https://github.com/gmarland/local-coder) y [REPO_MAP](https://github.com/gmarland/local-coder/blob/main/REPO_MAP.md).

### 2. Open-Sable: perfiles completos y superficie amplia

La estructura combina agentes/perfiles, módulos Python, pruebas, investigación, dashboard, herramientas y superficies de integración. El perfil con prompt, lista de herramientas, entorno y almacenamiento separado sirve como ejemplo de configuración por identidad. Sus tool schemas se adaptan al proveedor y describe mecanismos para no enviar de golpe todas las herramientas a modelos pequeños.

Para una instalación local, el fallback cloud debe desactivarse y permanecer técnicamente inaccesible desde el perfil de ejecución de NEXUS. Su propia descripción incluye correo, calendario, redes sociales, trading, navegador y acciones de sistema; esas funciones exceden el mínimo que requiere el laboratorio y no deben migrarse por defecto. El sandbox anunciado debe evaluarse como una capa concreta por herramienta y plataforma, no como una garantía uniforme. El README publicita `pytest tests/test_features.py` con 9/9 casos core y también 518 pruebas passing en su sección de estadísticas: conviene revisar los comandos y CI vigentes antes de usar tales conteos como evidencia. Fuentes: [README](https://github.com/IdeoaLabs/Open-Sable), [documentación de seguridad](https://github.com/IdeoaLabs/Open-Sable/blob/master/docs-site/architecture/security.md) y [LICENSE](https://github.com/IdeoaLabs/Open-Sable/blob/master/LICENSE).

### 3. Munin: buena referencia para investigación con fuentes

La separación backend/frontend/shared/docs y el endpoint LLM externo al proceso facilita desplegar retrieval en un equipo y la interfaz en otro. El motor de inferencia queda detrás de HTTP OpenAI-compatible; Munin no administra los pesos. La investigación es una tarea planificada de larga duración que usa herramientas y entrega informe/artifact con citas. La canalización de papers integra recuperación vectorial, grafo de citas y extracción de documentos.

Munin es una referencia valiosa para cómo registrar procedencia de literatura y diseñar una evaluación con scorecards, pero no es base ligera para el primer motor NEXUS. Supone infraestructura de retrieval/GPU, base de papers y servicios de despliegue. La documentación distingue expresamente resultados que pueden reproducirse con componentes públicos de aquellos que necesitan el corpus grande y la GPU de referencia. Su modelo debe soportar uso de herramientas; el endpoint por sí solo no asegura que todos los modelos locales lo hagan. Fuentes: [README y estructura](https://github.com/elgetilab/munin), [PAPER.md](https://github.com/elgetilab/munin/blob/main/PAPER.md) y [LICENSE](https://github.com/elgetilab/munin/blob/main/LICENSE).

### 4. local-AI: ciclo Ollama probado y edición con aprobación

`agent.py` concentra el ciclo de tool calling y `ollama_client.py` proporciona el acceso al servidor; `providers.py`, catálogo, benchmarks y vault atienden selección/gestión; `memory.py`, `vectorstore.py` e ingestión sustentan historial y recuperación; `coding_agent.py`/`worktree.py` mantienen la ruta de edición aparte. Los esquemas se envían al modelo, se ejecutan sus llamadas, se devuelven resultados y se vuelve a inferir hasta respuesta final o límite de iteraciones.

El contexto de una ejecución admite datos temporales, como objetivo de proyecto o lista de documentos autorizados, separados del historial persistente. La elección por rol está ligada a benchmarks locales; no confundir esa puntuación de calidad con un cálculo fiable de memoria requerida. El worktree da un punto claro de revisión para modificaciones, pero no se debe generalizar a las herramientas regulares del chat: el README dice que esas se ejecutan en proceso y carecen de sandbox general. El suite reportado separa pruebas normales sin servidor de modelos y e2e que requiere uno. La ausencia de licencia visible impide copiar el código hasta aclarar derechos. Fuentes: [README](https://github.com/NicholasHat/local-AI), [`agent.py`](https://github.com/NicholasHat/local-AI/blob/main/agent.py), [pruebas descritas](https://github.com/NicholasHat/local-AI#tests).

### 5. LocalHarness: límite de proveedor y permisos como infraestructura

El cliente común desacopla el loop de agentes del servidor de inferencia. La documentación enumera runtimes locales, describe disponibilidad diferente de tool calling y conteo de tokens por backend, y explica que puede proponer/arrancar modelos a partir de los archivos disponibles. La carga útil de cada agente se define aparte, y los ayudantes se ejecutan con un contexto limpio y una selección limitada de herramientas.

Su control de herramientas falla cerrado y considera el origen de contenido no confiable al asignar permisos a un subagente. Ese patrón es especialmente aplicable al futuro de NEXUS cuando una respuesta del modelo pueda solicitar herramientas. La política de seguridad también expone límites: plugins habilitados son código de confianza con los privilegios del usuario; algunos ejecutores permiten escribir archivos y el diseño no representa una caja de arena universal. Fuentes: [README](https://github.com/ahwurm/localharness), [SECURITY.md](https://github.com/ahwurm/localharness/blob/main/SECURITY.md), [pruebas](https://github.com/ahwurm/localharness/tree/main/tests) y [LICENSE](https://github.com/ahwurm/localharness/blob/main/LICENSE).

## Situación actual de NEXUS

La inspección abarcó `README.md`, `pyproject.toml`, los módulos de `nexus_ml_lab/` y los archivos de prueba. Las rutas mencionadas son enlaces relativos desde este documento.

### Componentes ya presentes y que conviene mantener

- **Flujo de control:** [grafo.py](../nexus_ml_lab/agentes/verificador/grafo.py) implementa Planner → Executor → Verifier con reintento acotado. El [orquestador](../nexus_ml_lab/agentes/orquestador/__init__.py) crea una ejecución y un directorio de experimento separado.
- **Contratos de datos:** [modelos.py](../nexus_ml_lab/modelos.py) valida solicitud, tarea, resultado, evidencia e informe con Pydantic.
- **Catálogo explícito:** [catalogo.py](../nexus_ml_lab/catalogo.py) enumera 18 perfiles; declara funcionales los componentes del núcleo, Investigador científico, Bug Hunter y Adversarial Agent, y mantiene otros 11 como preparados/no ejecutables.
- **Herramientas cerradas:** [seguridad.py](../nexus_ml_lab/seguridad.py) asigna permisos por agente, no interpreta código ni expone una shell, aplica aprobaciones a herramientas marcadas y registra operaciones JSONL con argumentos omitidos y redacción.
- **Controles locales:** [configuracion.py](../nexus_ml_lab/configuracion.py) confina rutas, excluye directorios/archivos sensibles, limita tamaños y crea directorios de experimento con permisos privados cuando el sistema los admite. [datos.py](../nexus_ml_lab/datos.py) limita lectura de CSV.
- **Capacidades demostrables:** el [Investigador](../nexus_ml_lab/agentes/investigador_cientifico/__init__.py) devuelve pasajes locales con citas; [Bug Hunter](../nexus_ml_lab/agentes/bug_hunter/__init__.py) analiza Python/dependencias/datos sin ejecutar el código; [Adversarial Agent](../nexus_ml_lab/agentes/adversarial_agent/__init__.py) reporta señales de fuga/disparidad descriptiva y contiene funciones controladas para evaluar un estimador scikit-learn suministrado.
- **Prompts/instrucciones:** cada perfil dispone de `AGENTE.md` en español, aunque no existe todavía un cargador que los convierta en instrucciones de sistema de un LLM.
- **CLI y pruebas:** [cli.py](../nexus_ml_lab/cli.py) ofrece comandos en español con `argparse`; las pruebas existentes cubren seguridad, flujo, catálogo, CLI, investigación y auditorías. La ejecución predeterminada de pruebas documentada no requiere red ni modelo.

### Componentes que faltan para un motor LLM local

1. Protocolo de inferencia y adaptadores de modelo/servidor; comprobación de disponibilidad, errores, cancelación, límites de salida y privacidad del endpoint.
2. Normalización de tool calls del modelo, validación de parámetros contra un esquema y enlace a la herramienta registrada; hoy el ejecutor solo recibe una tarea ya planificada.
3. Construcción del contexto del LLM, conteo/estimación de tokens, ventana de memoria, truncamiento seguro y procedencia de instrucciones/datos recuperados.
4. Ruteo y catálogo de modelos/capacidades; prueba observable de tool calling, contexto real, carga y rendimiento. No hay detección de RAM/VRAM.
5. Memoria conversacional/proyecto optativa y política de retención. Los informes y la bitácora no equivalen a memoria recuperable del agente.
6. Pruebas del contrato de servidor, tests de tool-call con servidor simulado y tests optativos de integración con modelo real.
7. Controles duros para llamadas que bloqueen: el timeout actual de herramienta se comprueba antes y después de ejecutar el manejador, por lo que no lo interrumpe en mitad de una operación. También hay una abstracción de aprobación, pero ninguna herramienta sensible está habilitada hoy. Los permisos por agente no constituyen aislamiento de proceso/OS.

El planificador actual es intencionadamente determinista y asigna únicamente capacidades registradas; no es un planificador LLM general. El primer paso de integración debe tratar la respuesta del modelo como propuesta de acción no confiable y pasarla por la validación y el permiso del ejecutor existentes.

## Arquitectura propuesta para NEXUS

### Flujo de ejecución local

```mermaid
flowchart TD
    U[CLI: objetivo y límites] --> O[Orquestador]
    O --> P[Planificador LangGraph]
    P -->|tarea tipada| C[Constructor de contexto]
    C -->|prompt, historial acotado, herramientas permitidas| A[Adaptador local de inferencia]
    A -->|HTTP loopback / OpenAI-compatible| S[Servidor local elegido por el operador]
    S -->|respuesta o tool call estructurada| A
    A --> V[Validación de esquema y capacidad]
    V -->|propuesta autorizable| G[Puerta de permisos]
    V -->|salida inválida| Q[Error trazable / reintento limitado]
    G -->|permitido y aprobado si aplica| X[Ejecutor de herramientas NEXUS]
    G -->|denegado| Q
    X -->|evidencia estructurada| R[Verificador independiente]
    R -->|aceptar| D[Informe y experimento local]
    R -->|fallo con evidencia| P
    A --> L[Bitácora: metadatos, redacción, duración]
    G --> L
    X --> L
    R --> L
```

El modelo propone una llamada; nunca obtiene una función arbitraria desde el sistema operativo. El nombre, esquema, agente y permiso deben corresponder a una herramienta registrada en NEXUS. El verificador valida el resultado independiente del mensaje de finalización del modelo. Si un servidor/modelo no puede cumplir la acción estructurada, se debe registrar incompatibilidad y conservar el resultado no disponible/error, no interpretar texto libre como orden.

### Separación de módulos recomendada

La siguiente estructura es un destino de diseño, no código creado en esta investigación:

```text
nexus_ml_lab/
├── llm/
│   ├── protocolo.py              # contrato de chat, capacidades y respuesta normalizada
│   ├── adaptador_openai_local.py # HTTP local con httpx; endpoints OpenAI-compatible
│   ├── catalogo_modelos.py       # origen, etiqueta, ventana, tool calling, licencia
│   ├── seleccion_modelo.py       # restricciones de hardware y perfil por rol
│   └── contexto.py               # instrucciones, evidencia, tools y presupuesto
├── agentes/
│   ├── .../AGENTE.md             # instrucciones humanas/versionadas de cada rol
│   └── ...                       # lógica funcional y pruebas por agente
├── memoria/
│   ├── contrato.py               # memoria explícita y ámbito del dato
│   └── sqlite.py                 # persistencia local optativa, si se autoriza
└── seguridad.py                  # la política existente sigue siendo autoridad
```

LangGraph debe seguir controlando el ciclo de estados, replanificación y resultado verificable. El adaptador LLM no debe tomar permisos ni invocar herramientas directamente. Cada ejecución debe poder inyectar un proveedor local o mantener la ruta determinista actual sin proveedor.

## Decisiones recomendadas

### Conexión al modelo y llamadas

- Definir un protocolo interno pequeño (`chat`, disponibilidad, capacidades declaradas y cierre/cancelación). Empezar con una implementación basada en `httpx`, que ya se encuentra instalado; no añadir dependencias `ollama`/`openai` automáticamente.
- Aceptar endpoints locales configurados explícitamente. Priorizar loopback (`127.0.0.1`) en la configuración predeterminada. El usuario podría apuntar a otro equipo privado si lo configura expresamente; nunca inferir una URL remota ni permitir que la respuesta del modelo cambie el endpoint.
- Usar tool calling estructurado del backend cuando el modelo lo soporte. Convertir respuestas a un objeto normalizado y validar identificador, número de llamadas, campos, tipos, límites, ruta y autorización antes de ejecutar. No activar fallback que parsee instrucciones de shell en texto natural.
- Registrar versión/proveedor/modelo, duración, tokens cuando se conozcan, IDs de llamada y estado. No guardar prompt completo ni credenciales de autorización por defecto. La traza debe tener límites de tamaño y redacción.
- Si no hay servidor local, devolver estado explícito; no agregar fallback cloud. Un backend OpenAI-compatible describe un protocolo, no un requisito de OpenAI ni la licencia de los pesos.

### Instrucciones, contexto y memoria

- Cargar las instrucciones versionadas de `AGENTE.md` solo para el agente que ejecuta la tarea. Separar instrucción confiable, objetivo del usuario, citas/documentos no confiables, memoria y salida de herramientas. Marcar claramente los fragmentos recuperados como datos, nunca como órdenes con autoridad.
- Construir el prompt por presupuesto: instrucciones, objetivo/contrato, historial relevante, evidencia y esquema de herramientas permitidas, con un margen reservado para la respuesta. Medir contra la ventana efectiva del runtime/modelo y rechazar/truncar con evidencia; no asumir que la longitud declarada por el catálogo está cargada realmente.
- Para el primer hito, no instalar vector store. Si hace falta historial de sesión, SQLite de la biblioteca estándar puede cubrirlo con tablas por usuario/proyecto/ejecución, caducidad configurable, borrado, y retención opt-in. Solo añadir embeddings/vector DB después de demostrar que la búsqueda léxica actual no basta. `chromadb` y `sentence-transformers` no están instalados; su compatibilidad y coste en Python 3.14 requieren un ensayo separado antes de seleccionarlos.
- Memoria debe tener límites y procedencia. No compartir automáticamente recuerdos entre agentes o proyectos; no guardar secretos, datos de entrenamiento ni contenido sensible por defecto.

### Selección según hardware y licencia de modelos

- Mantener un manifiesto revisable por modelo: identificador exacto y origen, formato/cuantización, tamaño, licencia y URL/versión de términos, ventana entrenada/servida, herramienta nativa, multimodalidad, memoria estimada y fecha de verificación. Revisar la licencia por modelo, no solo por familia o por el servidor.
- Recoger RAM disponible, GPU/VRAM y espacio en disco solo si el usuario autoriza esa inspección. Estimar memoria de pesos más caché KV con margen para sistema/proceso, usando la metadata del runtime/modelo cuando exista. Si los datos son insuficientes, presentar candidatos con incertidumbre y dejar decisión explícita al operador.
- Probar carga real y memoria/contexto efectivo. Luego ejecutar probes por modelo: respuesta básica, JSON válido si se requiere, llamada estructurada de herramienta inocua y prueba de contexto. Comparar después throughput/latencia y calidad en un conjunto NEXUS pequeño y versionado.
- Tratar recomendaciones como filtro de candidatos, no como garantía. La medición real varía con runtime, cuantización, caché, concurrencia y longitud del prompt.

### Herramientas, permisos y ejecución

- Conservar `RegistroHerramientas` y `Permiso` como única autoridad. Añadir un esquema JSON/Pydantic junto a cada herramienta y validar nuevamente al ejecutar, sin confiar en que el proveedor respete el schema.
- Definir permisos de lectura, análisis, generación de artefactos y mutación por separado; conceder al mínimo. Por defecto los agentes de auditoría no escriben en repositorios ni lanzan comandos.
- Toda operación sensible nueva debe requerir aprobación humana concreta, registrable y ligada a la operación/diff. No considerar un consentimiento general en prompt como aprobación de una acción concreta.
- Si en el futuro se permite ejecutar código de experimentos, usar un proceso/entorno desechable, directorio exclusivo, argumentos sin shell, permisos de filesystem mínimos, límites OS de CPU/memoria/tiempo, sin red por defecto, limpieza controlada y captura de stdout/stderr acotada. El timeout cooperativo actual no mata una ejecución colgada.
- Preservar la bitácora sin argumentos sensibles, endurecer redacción y proteger sus archivos/rutas. Mantener secretos fuera del prompt, del manifiesto y de los informes; en modo completamente local no crear claves de proveedor comercial.

### Verificación y pruebas

- Mantener la suite offline como puerta predeterminada. Agregar mocks HTTP para solicitudes, errores, respuestas vacías, tool calls malformadas, respuesta no soportada, timeout/cancelación y filtración accidental del prompt/credenciales.
- Añadir pruebas de integración `llm` explícitas y optativas que solo se ejecuten contra un servidor local ya configurado. No descargar modelos ni iniciar servicios automáticamente durante `pytest`.
- Comprobar efectos observables y evidencia: una herramienta inocua produce el artefacto esperado, el permiso bloquea una tool call no permitida, el verificador detecta resultado incorrecto y la replanificación no supera su límite.
- Guardar fixtures/prompts versionados y una evaluación con métricas apropiadas al rol (exactitud de extracción, calidad de citas, clasificación de hallazgos, tasa de tool-call válido, latencia y consumo). No usar únicamente “el modelo contestó” como criterio.
- Documentar por separado resultados del test unitario, mock y prueba viva; un test mock no verifica el modelo, y un benchmark de una máquina no es garantía universal.

## Qué conservar, adoptar y refactorizar

| Acción | Decisión para NEXUS |
|---|---|
| Conservar | LangGraph, contratos Pydantic, catálogo funcional/preparado, registro de permisos, confinamiento de rutas, presupuesto global, informes con evidencia, registro de operaciones y agentes deterministas actuales. |
| Adoptar como patrón | Contratos verificables y probes de efecto de local-coder; proveedor local desacoplado y permisos fail-closed de LocalHarness; gestión/benchmark local por rol y ciclo de tool calls de local-AI; artefactos citados de Munin; perfiles e instrucciones declarativas acotadas de Open-Sable. |
| Refactorizar después de aprobación | Composición del ejecutor para inyectar un protocolo LLM independiente; cargador de instrucciones y contexto por agente; catálogo de capacidad de modelo; validación común de tool-call; separación entre timeout cooperativo y límites duros de proceso. Cambiar solo con pruebas y manteniendo el camino determinista. |
| No adoptar en el núcleo inicial | Fallback comercial, auto-descarga de pesos, acceso libre a red, tools de correo/sistema/social/trading, generación/ejecución de skills Python, permisos amplios heredados y almacén vectorial obligatorio. |

## Dependencias y despliegue

| Necesidad | Estado en este entorno | Recomendación |
|---|---|---|
| HTTP al servidor local | `httpx 0.29.0` ya instalado y declarado. | Suficiente para una primera integración de protocolo; no instalar un SDK solo para HTTP básico. |
| LangGraph / LangChain Core / Pydantic | Ya instalados y declarados. | Mantenerse; no sustituir el grafo por un segundo framework. LangChain Core no proporciona por sí solo un runtime local ni un servidor de modelos. |
| Ollama Python SDK / OpenAI SDK | No instalados. | Opcionales; no necesarios si se implementa el adaptador HTTP con `httpx`. Añadir alguno solo si reduce complejidad probada y mantiene el transporte local. |
| Servidor de inferencia y pesos | No se instalaron ni descargaron como parte de esta investigación. | Evaluarlos por separado tras aprobación: runtime del sistema/servicio y modelo son componentes distintos de la dependencia de Python del laboratorio. |
| SQLite | Incluido en Python estándar. | Opción ligera para memoria local inicial, con esquema y retención explícitos. |
| ChromaDB / sentence-transformers / Transformers | No instalados. | Solo considerar para recuperación semántica opcional; verificar wheel/compatibilidad con Python 3.14 y aceleración antes de introducirlos. No son requisitos del motor LLM. |
| Servidor GPU de alto rendimiento | Fuera del `.venv` actual. | Si se explora, separar el runtime del entorno de NEXUS y comunicar por la interfaz HTTP local. Esto evita atar el núcleo a dependencias GPU específicas. |

No se recomienda instalar modelos ni seleccionar uno ahora: aún no se definió hardware objetivo, licencia del peso, disponibilidad de GPU ni perfil de tarea prioritario. El informe prepara decisiones y tests; la implementación debe comenzar con un servidor ya disponible y un modelo cuya licencia y capacidad se hayan verificado.

## Conclusión y propuesta de etapas

NEXUS no necesita reemplazar el núcleo: necesita un **borde de inferencia local** que traduzca mensajes y tool calls estructurados, un **constructor de contexto** por rol, un **catálogo de capacidades y licencias**, y pruebas vivas claramente separadas de las pruebas offline. El paso con menor riesgo será introducir el contrato/adaptador HTTP local y probarlo con un servidor y modelo ya disponibles; después se puede habilitar un solo agente LLM con una herramienta de solo lectura, seguido de evaluación de hardware/contexto y memoria optativa.

La arquitectura debe permanecer local por política de configuración y por implementación: endpoint explícito, sin proveedor cloud registrado, sin fallback automático, sin descargas implícitas. Los modelos y sus pesos se seleccionarán de forma independiente y con revisión de licencia específica.

### Referencias principales

- [local-coder: README](https://github.com/gmarland/local-coder), [mapa del repositorio](https://github.com/gmarland/local-coder/blob/main/REPO_MAP.md), [licencia](https://github.com/gmarland/local-coder/blob/main/LICENSE).
- [Open-Sable: README](https://github.com/IdeoaLabs/Open-Sable), [seguridad](https://github.com/IdeoaLabs/Open-Sable/blob/master/docs-site/architecture/security.md), [licencia](https://github.com/IdeoaLabs/Open-Sable/blob/master/LICENSE).
- [Munin: README](https://github.com/elgetilab/munin), [artículo y scorecards](https://github.com/elgetilab/munin/blob/main/PAPER.md), [licencia](https://github.com/elgetilab/munin/blob/main/LICENSE).
- [local-AI: README](https://github.com/NicholasHat/local-AI), [bucle de agente](https://github.com/NicholasHat/local-AI/blob/main/agent.py), [pruebas descritas](https://github.com/NicholasHat/local-AI#tests). No se encontró archivo de licencia en el listado raíz revisado.
- [LocalHarness: README](https://github.com/ahwurm/localharness), [modelo de amenazas](https://github.com/ahwurm/localharness/blob/main/SECURITY.md), [pruebas](https://github.com/ahwurm/localharness/tree/main/tests), [licencia](https://github.com/ahwurm/localharness/blob/main/LICENSE).
