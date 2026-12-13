# Arquitectura LLM de NEXUS ML LAB

## Qué hace

NEXUS usa Nemotron como supervisor opcional para proponer un plan tipado, pedir una replanificación acotada tras un fallo y redactar una síntesis del informe. El grafo LangGraph, el registro de herramientas, los permisos, las validaciones y el Verifier siguen bajo control de NEXUS. El modelo no ejecuta funciones del sistema y no puede elegir otro endpoint.

El adaptador usa httpx y el endpoint OpenAI-compatible de NVIDIA. Configura chat_template_kwargs.enable_thinking según reasoning_effort y solicita contenido no vacío en llamadas con herramientas para que el razonamiento de Nemotron no oculte el tool call estructurado:

```text
POST https://integrate.api.nvidia.com/v1/chat/completions
Modelo predeterminado: nvidia/nemotron-3-ultra-550b-a55b
Autenticación: Authorization: Bearer NVIDIA_API_KEY
```

## Flujo de supervisión

```mermaid
flowchart LR
    U[Objetivo y entradas del usuario] --> P[Planner NEXUS]
    P -->|modo local| PD[Plan determinista]
    P -->|NVIDIA habilitado| N[Nemotron propone plan tipado]
    N --> V[Validación Pydantic, registro y permisos]
    PD --> V
    V --> E[Executor: herramientas permitidas]
    E --> R[Verifier independiente]
    R -->|válido| D{¿hay tarea dependiente?}
    R -->|error y quedan intentos| N
    R -->|error sin intentos| D
    D -->|sí, tras validar predecesora| E
    D -->|no| S[Nemotron redacta síntesis opcional]
```

El plan está limitado por `max_tareas`; cada tarea puede reintentarse según `max_intentos`. El supervisor solo puede proponer dependencias hacia tareas anteriores. El ejecutor omite una tarea si alguna dependencia no pasó el Verifier. Al replanificar, Nemotron conserva el identificador y las dependencias de la tarea fallida; NEXUS valida otra vez la herramienta y sus parámetros antes de repetirla. El resumen final recibe los resultados tipados y los estados/motivos producidos por el Verifier; la síntesis del modelo no modifica esos resultados.

La capa de protocolo normaliza texto, uso de tokens y `tool_calls`. Nemotron solo puede invocar la función declarativa `proponer_plan` o `proponer_replanificacion`; NEXUS valida el resultado con Pydantic, cruza el nombre/agente/parámetros con el registro cerrado, valida referencias de archivos contra los valores del usuario y luego pasa la tarea al ejecutor. Las llamadas de herramientas que aparecen en una respuesta no se ejecutan directamente.

## Tratamiento externo de datos

Este modo **no es completamente local**. Al activar NVIDIA, NEXUS envía a un servicio externo el objetivo redactado, metadatos de tareas y los esquemas públicos de herramientas. Las rutas de documentos/CSV, nombres de columnas y carpetas de imágenes se sustituyen por alias opacos en las referencias estructuradas; el texto libre del objetivo sigue enviándose después de redactar credenciales reconocidas. Para corregir un fallo se envía el estado y el motivo independiente del Verifier, no el mensaje crudo de error; para la síntesis final se envían resúmenes no fallidos, métricas y verificaciones, no los extractos de evidencia ni el contenido bruto de documentos/CSV. La credencial se envía solamente en la cabecera Bearer y no se incorpora a mensajes, logs ni informes. El proveedor puede registrar solicitudes conforme a sus condiciones de servicio; revise la [referencia API](https://build.nvidia.com/nvidia/nemotron-3-ultra-550b-a55b/apireference), el [model card](https://build.nvidia.com/nvidia/nemotron-3-ultra-550b-a55b/modelcard) y las [condiciones NVIDIA](https://developer.nvidia.com/terms).

El modo NVIDIA se activa únicamente con `NEXUS_LLM_PROVIDER=nvidia` y una clave configurada. Sin clave, la CLI falla antes de iniciar una solicitud. Con el proveedor deshabilitado se conserva el planificador determinista y no se llama a la red. No hay fallback hacia otros proveedores.

### Supervisión del proyecto CSV autónomo

`proyecto-csv` se mantiene offline por defecto aunque la clave exista. La opción `--supervisor-nvidia` solicita que Nemotron proponga la columna objetivo y el tipo de problema mediante una herramienta JSON tipada. Antes de la llamada, la CLI muestra un aviso de privacidad. El mensaje contiene la instrucción original y metadatos estructurales (nombres de columnas, tipos, valores distintos, faltantes, constantes e indicio de identificador); no contiene filas, muestras ni valores de celda. Nemotron no puede acceder a archivos, comandos ni herramientas de sistema.

NEXUS valida que la columna exista, que el tipo sea compatible con las propiedades observadas y que la confianza autoinformada alcance el umbral local. Si la respuesta es ambigua o propone un nombre inexistente, LangGraph bloquea el entrenamiento dependiente. La planificación de tareas, el registro, los permisos, la ejecución, las auditorías y el Verifier continúan localmente. Para cada ejecución autónoma, el evaluador vuelve a calcular métricas e integridad de artefactos sin pedir a Nemotron que genere cifras.

El comando con Nemotron debe usarse solo tras autorizar el envío externo de la instrucción y los metadatos:

```bash
.venv/bin/python -m nexus_ml_lab proyecto-csv --raiz . \
  --csv ejemplos/clientes_demo.csv --instruccion ejemplos/objetivo_demo.txt --supervisor-nvidia
```

## Configuración

```bash
cp .env.example .env
chmod 600 .env
$EDITOR .env
```

Edite el archivo local y añada su clave sin pegarla en el repositorio ni en el chat:

```dotenv
NEXUS_LLM_PROVIDER=nvidia
NVIDIA_API_KEY=                         # configure este valor localmente
NEXUS_LLM_MODEL=nvidia/nemotron-3-ultra-550b-a55b
NEXUS_LLM_TIMEOUT=90
NEXUS_LLM_RETRIES=1
NEXUS_LLM_MAX_TOKENS=4096
NEXUS_LLM_REASONING_EFFORT=medium
```

El endpoint no se lee de `.env` ni de la salida del modelo. Para migrar de proveedor se implementa un adaptador nuevo detrás de `ProveedorChat`; no se habilita otro servicio ni se hace fallback automáticamente. La clave en el entorno del proceso puede sustituir la del `.env`, siempre que el proveedor NVIDIA esté activado explícitamente.

## Iniciar y comprobar

Sin configuración de NVIDIA, NEXUS funciona en su modo determinista habitual:

```bash
.venv/bin/python -m nexus_ml_lab agentes
.venv/bin/python -m nexus_ml_lab ejecutar "Audita el código" --raiz .
```

Con el proveedor activo, `ejecutar` muestra en stderr un aviso de procesamiento externo antes de inferir, genera el plan Nemotron y mantiene el mismo registro/verificador. `investigar` y `auditar-codigo` continúan siendo comandos locales deterministas.

Pruebas sin red ni clave:

```bash
.venv/bin/python -m pytest
.venv/bin/python -m ruff check nexus_ml_lab tests
.venv/bin/python -m mypy nexus_ml_lab
```

Las pruebas de protocolo usan `httpx.MockTransport`. La prueba viva de NVIDIA está marcada `nvidia`, se omite normalmente y solo se ejecuta con clave y autorización explícita:

```bash
export NEXUS_LLM_PROVIDER=nvidia
export NEXUS_EJECUTAR_PRUEBAS_NVIDIA=1
.venv/bin/python -m pytest -m nvidia -v
```

Una inferencia viva puede consumir cuota y comparte el prompt con NVIDIA. No use la prueba viva con información sensible.

## Límites deliberados

- Las solicitudes no streaming reintentan solo errores de conexión antes de establecer canal y estados transitorios seleccionados (429/5xx). No reintentan timeouts de lectura, autenticación, errores 4xx ni streams parciales. Streaming no reintenta. Un timeout después de que el proveedor procese un POST podría duplicar el costo, por eso no se repite automáticamente.
- Streaming expone solamente deltas de texto. Las llamadas a herramientas se consumen en modalidad no streaming y pasan validación tipada.
- No se conserva razonamiento privado del modelo. Se registran proveedor/modelo, ID de ejecución, duración, estado HTTP y número de tool calls; el conteo de tokens se conserva bajo `uso_modelo` (`entrada`, `salida`, `total`) porque los campos genéricos `*_tokens` permanecen redactados como defensa ante secretos con nombres similares. Nunca se guardan prompts, cabeceras, parámetros de herramientas ni contenido de respuesta.
- Los límites de tiempo de cada herramienta se comprueban antes y después de ejecutarla. El límite posterior es cooperativo: una función síncrona que exceda su tiempo se marca como fallida al terminar, pero no se interrumpe a mitad de ejecución. Los timeouts HTTP sí acotan cada solicitud remota.
- La API alojada es una dependencia externa y no equivale a un motor LLM local. Nemotron publica pesos bajo [OpenMDW-1.1](https://openmdw.org/), pero este proyecto usa el endpoint alojado de NVIDIA.

## Fuentes técnicas NVIDIA

- [Referencia del endpoint Nemotron 3 Ultra](https://build.nvidia.com/nvidia/nemotron-3-ultra-550b-a55b/apireference): URL, modelo, autenticación, modos de respuesta y límites de salida.
- [Model card Nemotron 3 Ultra](https://build.nvidia.com/nvidia/nemotron-3-ultra-550b-a55b/modelcard): capacidades, tool calling, modo de razonamiento, requisitos de despliegue y licencia de pesos.
- [Referencia de APIs NIM](https://docs.api.nvidia.com/nim/reference/llm-apis): endpoint del catálogo NVIDIA.
