# Arquitectura del CSV Engine — Beta 1.0

## Flujo de ejecución

```mermaid
flowchart LR
    U[CSV e instrucción] --> P[Perfil estructural local]
    P --> S{Supervisor elegido}
    S -->|Offline| PL[Planificador local]
    S -->|Opt-in| N[Nemotron: plan tipado]
    N --> PLG[LangGraph]
    PL --> PLG
    PLG --> CD[Científico de datos: interpreta objetivo]
    CD --> ML[Ingeniero ML: CV, ajuste y holdout]
    ML --> BH[Bug Hunter]
    ML --> AA[Adversarial Agent]
    ML --> EV[Evaluador independiente]
    ML --> RC[Revisor AST]
    BH --> VF[Verifier]
    AA --> VF
    EV --> VF
    RC --> VF
    VF -->|Fallo con reintento limitado| PLG
    VF -->|Auditorías requeridas aprobadas| A[Publicación atómica]
    A --> M[Entrega, reproducción e inferencia]
```

La ruta CSV emplea seis roles de trabajo: Científico de datos, Ingeniero ML, Bug Hunter, Adversarial Agent, Evaluador de modelos y Revisor de código. Orquestador, Planificador, Ejecutor y Verificador forman el plano de control. Los 18 perfiles del catálogo indican disponibilidad de herramientas acotadas; no significan 18 especialistas autónomos completos ni que participen todos en este flujo.

El LLM nunca recibe filas ni valores del CSV. Las respuestas de plan y objetivo se validan con Pydantic y después contra el registro de herramientas. El planificador no puede cambiar las rutas ni límites de usuario, agregar herramientas, leer archivos arbitrarios o ejecutar código. El proveedor real solo puede usarse por opt-in explícito; tests usan mocks.

## Datos y selección

1. `leer_csv_seguro` valida ruta confinada, tamaño, filas, encabezados y columnas duplicadas.
2. El Científico de Datos perfila tipos, cardinalidad, faltantes, duplicados, constantes, IDs y posibles extremos. El objetivo se confirma por instrucción o campo explícito; una decisión ambigua detiene el entrenamiento.
3. Las exclusiones por fuga, constantes e identificadores se determinan sobre train. Imputación, escalado y OneHotEncoder viven en pipelines y se ajustan dentro de cada fold.
4. La partición de clasificación estratifica y la selección se realiza por F1 macro; regresión minimiza MAE. El holdout no participa en búsqueda CV ni en elegir candidato.
5. El evaluador independiente vuelve a crear los estimadores desde allowlist, repite CV y recalcula métricas holdout. Comprueba configuración, código, métricas y SHA-256 sin deserializar el Joblib.

El catálogo ordena baselines simples antes de candidatos más caros y depende de cardinalidad/presupuesto. Incluye lineales, regresión logística, Ridge, Lasso, árboles, Random Forest, Extra Trees, Gradient Boosting, KNN y MLP limitado a datos acotados. El catálogo no implementa aún Optuna, SVM ni HistGradientBoosting.

## Dependencias temporales y por entidad

La Beta 1.0 detecta nombres/columnas temporales y algunos identificadores de entidad repetidos. Bloquea el ajuste, deja perfil y evidencia, y no entrega modelo porque hoy el entrenamiento tabular general usa partición aleatoria. Tampoco admite una estrategia simultánea temporal y agrupada. La extensión correcta debe añadir partición de grupos o cronológica tanto al entrenador como al generador reproducible, evaluador independiente y pruebas; hasta entonces el bloqueo es deliberado.

## Benchmark

Cada ejecución compara el candidato elegido contra el baseline lineal de Scikit-learn con las mismas filas, transformaciones, folds y holdout. Registra métricas CV, métricas holdout y segundos. El baseline se mide después de fijar el ganador y no participa en la selección. RSS pico describe el proceso entero desde su arranque, no una asignación de memoria por modelo; no hay benchmark que pruebe superioridad general.

La medición secuencial/concurrente registrada en [benchmark_csv_engine_v1.md](benchmark_csv_engine_v1.md) compara una ejecución con un trabajador y otra con dos usando el mismo dataset y semilla. Es una observación de una sola pareja, no una estimación estadística.

## Proyecto, ejecución y entrega

- `id_proyecto`: SHA-256 corto de versión de motor, dataset, instrucción, objetivo, tipo y semilla/presupuesto de experimentos. El límite de concurrencia es un parámetro de ejecución registrado y no crea otro proyecto de ML.
- `id_ejecucion`: identificador aleatorio por corrida, conservado en `.nexus_ml_lab/experimentos/`.
- `resultados/<id_proyecto>/entrega_final/`: salida oficial única para esa configuración. El manifiesto cubre todos los archivos salvo a sí mismo.
- Si ya existe `entrega_final`, una repetición no sobrescribe. Cambiar semilla, presupuesto, objetivo o instrucción crea otro identificador de proyecto.
- Los archivos se escriben en un staging hermano y se hacen visibles con `rename` al final. No se borra ninguna carpeta histórica.

## Artefacto ejecutable e inferencia

El estado `modelo.json` es data-only, pero el estimador sklearn completo se conserva en Joblib para reproducir exactamente el pipeline. La inferencia acepta solo entregas bajo una carpeta `resultados`, verifica manifiesto, informe, auditorías, identidad de proyecto y que ambos Joblib publicados coincidan con la huella del informe antes de deserializar. La verificación SHA-256 detecta daños y modificaciones; no autentica un modelo si un atacante puede reemplazar modelo, informe y manifiesto conjuntamente. Por eso no se ofrece carga desde archivos Joblib externos ni se recomienda distribuir la carpeta a través de fuentes no confiables.

La entrada de inferencia requiere todas las columnas del pipeline en cualquier orden; el programa restaura el orden registrado. Las columnas extra se ignoran, las categorías desconocidas usan `handle_unknown=ignore`, los faltantes se imputan y errores de conversión numérica se rechazan. La salida no repite las filas originales y no reemplaza un CSV existente.

## Límites operativos

- Máximo de dos agentes concurrentes y un hilo interno por estimador.
- Límite de entrenamiento de 20 000 filas, presupuesto de candidatos y presupuesto temporal verificado entre candidatos.
- El tiempo de `Herramienta` se mide al acabar su función síncrona: no interrumpe una llamada nativa larga. No hay aislamiento de proceso ni cuota dura de RAM por experimento en esta versión.
- La serialización Joblib conserva el pipeline generado por NEXUS; el archivo no es un formato seguro de intercambio universal.
- La modalidad Nemotron procesa datos autorizados en un servicio externo. Offline no necesita red ni credencial.
