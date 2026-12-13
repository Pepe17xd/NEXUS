# Registro técnico histórico de fortalecimiento — v0.3.1

**Fecha del registro original:** 2026-12-11

**Estado:** nota de desarrollo; los resultados numéricos de casos locales y los manifiestos de sus archivos se conservan solo en el entorno de trabajo y no forman parte de la documentación pública.

Este documento resume decisiones técnicas que dieron forma a la Beta actual. No es un informe de rendimiento ni una certificación vigente. La arquitectura y los límites actuales están en [arquitectura del CSV Engine](arquitectura_csv_engine_v1.md), [arquitectura LLM](arquitectura_llm.md) y [guía CSV](laboratorio_csv.md).

## Reproducibilidad

Las revisiones de desarrollo mostraron que conservar una semilla no basta si cambia el preprocesamiento o la configuración del entrenamiento. Por eso la configuración reproducible registra partición, estrategia y cantidad de folds, métrica CV, semillas, candidatos, versiones y límite de hilos. Las transformaciones se ajustan dentro del pipeline y de cada fold. La reproducción numérica se refiere al mismo conjunto de datos y a versiones/plataformas comparables; no garantiza hashes binarios idénticos en cualquier entorno.

La verificación compara el estado data-only, el código reproducible y el artefacto serializado por hashes. Un hash detecta diferencias respecto del manifiesto, pero no autentica una entrega frente a quien pueda sustituir todos los archivos y recalcularlo.

## Auditoría adversarial

La auditoría mantiene separadas la perturbación gaussiana y la inyección de extremos, registra el score previo y posterior y calcula caídas absolutas. Los valores extremos se derivan de entrenamiento y se evalúan predictor por predictor; la evaluación es un estrés artificial, no una prueba completa de robustez. Los umbrales son heurísticos y no equivalen a significancia estadística. No cubre ataques adaptativos ni cambios de distribución exhaustivos.

## Evaluación independiente

El Evaluador reconstruye candidatos desde una lista cerrada, repite validación cruzada en train y recalcula las métricas en memoria. Contrasta separación de particiones, ausencia del objetivo entre predictores, transformaciones del pipeline, configuración, código reproducible y estado del modelo. Evita cargar Joblib durante la auditoría de entrenamiento porque su deserialización puede ejecutar código.

El Revisor de código inspecciona el AST del script reproducible; esa inspección no equivale a ejecutar el script ni a probar un sandbox. Los resultados de los auditores son evidencias con alcance delimitado y no una aprobación general de seguridad o calidad científica.

## Integración supervisada

La integración NVIDIA se mantiene opcional y desacoplada detrás del adaptador HTTP existente. Los planes pasan por esquemas Pydantic, catálogo de herramientas y permisos locales; el modelo no ejecuta comandos. Las pruebas offline con transporte simulado no verifican la disponibilidad del proveedor. La prueba viva se omite de la suite normal y requiere autorización y clave local; sus condiciones vigentes se documentan en [arquitectura LLM](arquitectura_llm.md).

## Límites que siguen vigentes

- La partición CSV general es aleatoria. Si el perfil detecta dependencias temporales o por grupo no compatibles, el sistema bloquea el ajuste; no implementa aún particiones temporales o agrupadas.
- Los límites de tiempo son cooperativos y no terminan una operación nativa en curso. No existe cuota dura de memoria por experimento.
- Las pruebas de robustez son controladas y limitadas, no una evaluación exhaustiva de seguridad, sesgo o distribución.
- Joblib es un formato ejecutable y solo debe cargarse desde entregas locales de confianza.
- La modalidad NVIDIA transmite contexto autorizado a un servicio externo y no es un motor completamente local.
