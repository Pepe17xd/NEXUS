# Informe del laboratorio CSV

**Estado:** completado

## Dataset

Filas: 500; columnas: 7; filas duplicadas: 0.
Identificador SHA-256: 6a221a46b4687a7ea3e4f99aab823d5ca43628fe72f8d61258b6c47dec734669

## Perfil de columnas

| Columna | Tipo | Distintos | Ausentes | Cardinalidad | Posible ID | Anomalías IQR |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| horas_estudio | numérica | 91 | 15 | 0.182 | no | 0 |
| asistencia | numérica | 301 | 15 | 0.602 | no | 0 |
| nota_previa | numérica | 128 | 0 | 0.256 | no | 0 |
| horas_sueno | numérica | 51 | 15 | 0.102 | no | 0 |
| acceso_internet | categórica | 2 | 0 | 0.004 | no | 0 |
| modalidad | categórica | 2 | 0 | 0.004 | no | 0 |
| nota_final | numérica | 129 | 0 | 0.258 | no | 0 |

## Objetivo y problema

Columna objetivo: nota_final.
Tipo sugerido: regresion.
Tipo confirmado: regresion.
- La columna contiene 500 objetivos válidos y 129 valores distintos.
- La cardinalidad relativa del objetivo es 0.258.
- El objetivo numérico tiene cardinalidad alta, compatible con una variable continua.

### Decisión del supervisor

confianza léxica local: 1.000; candidatos revisados: [{'columna': 'nota_final', 'puntuacion': 1.0}, {'columna': 'nota_previa', 'puntuacion': 0.5}].
- La instrucción coincide con los términos de la columna 'nota_final'.
- La puntuación léxica es 1.000 y supera al siguiente candidato por 0.500.
- La columna contiene 500 objetivos válidos y 129 valores distintos.
- La cardinalidad relativa del objetivo es 0.258.
- El objetivo numérico tiene cardinalidad alta, compatible con una variable continua.

## Preprocesamiento

Filas utilizables: 500.
Filas inválidas excluidas: 0.
Predictores numéricos: horas_estudio, asistencia, nota_previa, horas_sueno.
Predictores categóricos: acceso_internet, modalidad.
Columnas constantes excluidas: ninguna.
Identificadores excluidos: ninguno.
Fuga detectada en train: ninguna.
holdout antes de selección y CV; transformaciones ajustadas dentro de Pipeline

## Algoritmos probados

| Modelo | Estado | Criterio CV | Media | Desviación |
| --- | --- | --- | ---: | ---: |
| Regresión lineal | completado | neg_mean_absolute_error | -1.4986 | 0.0586 |
| Árbol de decisión | completado | neg_mean_absolute_error | -2.1485 | 0.0972 |
| Random Forest | completado | neg_mean_absolute_error | -1.6789 | 0.0401 |
| KNN | completado | neg_mean_absolute_error | -1.8505 | 0.0300 |
| Gradient Boosting | completado | neg_mean_absolute_error | -1.6514 | 0.0675 |

Gráfico comparativo: `comparacion_modelos.png`.

## Referencia convencional Scikit-learn

Baseline: Regresión lineal; CV: {'media': -1.4985878064474554, 'desviacion': 0.058641837904089056, 'puntuacion': 'neg_mean_absolute_error'}; holdout: {'mae': 1.7755594727822135, 'mse': 5.198340739033312, 'rmse': 2.279987004136934, 'r2': 0.54828174344827, 'filas_prueba': 125}.
Mismas filas y métricas; el tiempo del laboratorio también incluye selección, auditorías y publicación.

## Comparación y modelo seleccionado

Modelo elegido: **Regresión lineal**. Criterio: mayor puntuación media de validación cruzada en la partición train.

## Métricas de holdout

| Métrica | Valor |
| --- | ---: |
| mae | 1.7756 |
| mse | 5.1983 |
| rmse | 2.2800 |
| r2 | 0.5483 |
| filas_prueba | 125 |
| mae_media_cv | 1.4986 |
| variabilidad_mae_cv | 0.0586 |

Brecha train/test de score: 0.048852941263831995.

## Auditorías independientes

### bug_hunter

Hallazgos: 3.

| Código | Severidad | Hallazgo | Evidencia |
| --- | --- | --- | --- |
| DATOS_AUSENTES | baja | Valores ausentes en horas_estudio | columna=horas_estudio, ausentes=15/500 |
| DATOS_AUSENTES | baja | Valores ausentes en asistencia | columna=asistencia, ausentes=15/500 |
| DATOS_AUSENTES | baja | Valores ausentes en horas_sueno | columna=horas_sueno, ausentes=15/500 |
### adversarial_agent

Hallazgos: 0.

### revisor_codigo

Hallazgos: 0.

### evaluador_modelos

Hallazgos: 0.


## Limitaciones

- La evaluación es un holdout aleatorio; no sustituye una validación temporal o causal.
- La auditoría adversarial separa ruido gaussiano (sigma basado en train) y extremos univariados (mediana ± 10 IQR de train); sus umbrales son heurísticos sobre caída absoluta de score.
- La inferencia carga únicamente el joblib generado por NEXUS tras validar auditorías y hashes.
- modelo.joblib es un artefacto ejecutable generado por esta ejecución; no cargue archivos joblib externos.

## Conclusiones

Se seleccionó Regresión lineal mediante neg_mean_absolute_error con media -1.4986 en train.
El holdout se reservó para evaluación y no se usó para elegir el modelo.
Los auditores independientes documentaron 3 hallazgos.

## Exportación

Archivo: modelo.json; formato: nexus-modelo-tabular-json-v1; SHA-256: 68c020fc1a53d0f7a0fffcd9d9bdf70192cb036d6bf7e0c598e2e146def0eede.
Modelo ajustado: modelo.joblib; código de reproducción: reproducir.py; dependencias: requirements.txt.
El JSON es data-only. Joblib es serialización ejecutable: cargue únicamente este artefacto local generado por NEXUS.

## Supervisión y procesamiento

Motor: planificador_local_determinista.
La interpretación offline usa coincidencias explicables; no invocó NVIDIA Nemotron.

## Entrega

Directorio: `caso_prueba_01/resultados/b09869826071a47640d13e91/entrega_final`.
Archivos publicados: ['informe_csv.json', 'informe_csv.md', 'modelo.json', 'modelo.joblib', 'reproducir.py', 'requirements.txt', 'comparacion_modelos.png', 'auditoria.json', 'decisiones_agentes.json', 'configuracion_experimento.json', 'tiempos_ejecucion.json', 'README_resultados.md', 'informe_final.md', 'auditoria_final.json', 'metricas.json', 'configuracion.json', 'modelo_final.joblib', 'predecir.py', 'README.md', 'manifiesto_sha256.json'].

## Configuración y versiones

Semilla: 42; presupuesto de experimentos: 5; versiones: python 3.14.10, numpy 2.5.5, pandas 3.1.2, scikit_learn 1.10.0, joblib 1.6.0, threadpoolctl 3.8.0

