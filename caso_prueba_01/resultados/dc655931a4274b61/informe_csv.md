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

### Decisión del supervisor local

Confianza léxica: 1.000; candidatos revisados: [{'columna': 'nota_final', 'puntuacion': 1.0}, {'columna': 'nota_previa', 'puntuacion': 0.5}].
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
| Regresión lineal | completado | neg_mean_absolute_error | -1.4984 | 0.0586 |
| Árbol de decisión | completado | neg_mean_absolute_error | -2.1446 | 0.1092 |
| Random Forest | completado | neg_mean_absolute_error | -1.6766 | 0.0420 |
| KNN | completado | neg_mean_absolute_error | -1.8201 | 0.0461 |
| Gradient Boosting | completado | neg_mean_absolute_error | -1.6483 | 0.0650 |

Gráfico comparativo: `comparacion_modelos.png`.

## Comparación y modelo seleccionado

Modelo elegido: **Regresión lineal**. Criterio: mayor puntuación media de validación cruzada en la partición train.

## Métricas de holdout

| Métrica | Valor |
| --- | ---: |
| mae | 1.7758 |
| mse | 5.1993 |
| rmse | 2.2802 |
| r2 | 0.5482 |
| filas_prueba | 125 |
| mae_media_cv | 1.4984 |
| variabilidad_mae_cv | 0.0586 |

Brecha train/test de score: 0.04893239534124638.

## Auditorías independientes

### bug_hunter

Hallazgos: 3.

| Código | Severidad | Hallazgo | Evidencia |
| --- | --- | --- | --- |
| DATOS_AUSENTES | baja | Valores ausentes en horas_estudio | columna=horas_estudio, ausentes=15/500 |
| DATOS_AUSENTES | baja | Valores ausentes en asistencia | columna=asistencia, ausentes=15/500 |
| DATOS_AUSENTES | baja | Valores ausentes en horas_sueno | columna=horas_sueno, ausentes=15/500 |
### evaluador_modelos

Hallazgos: 0.

### adversarial_agent

Hallazgos: 1.

| Código | Severidad | Hallazgo | Evidencia |
| --- | --- | --- | --- |
| ADV_SENSIBILIDAD_VALORES_EXTREMOS | alta | El rendimiento cambia ante valores extremos controlados | score_base=0.5482; score_extremos=-4.0448; columnas=4 |
### revisor_codigo

Hallazgos: 0.


## Limitaciones

- La evaluación es un holdout aleatorio; no sustituye una validación temporal o causal.
- La auditoría adversarial aplica una perturbación gaussiana acotada a las columnas numéricas.
- modelo.json contiene estado JSON de datos; NEXUS aún no carga ni predice desde ese formato.
- modelo.joblib es un artefacto ejecutable generado por esta ejecución; no cargue archivos joblib externos.

## Conclusiones

Se seleccionó Regresión lineal mediante neg_mean_absolute_error con media -1.4984 en train.
El holdout se reservó para evaluación y no se usó para elegir el modelo.
Los auditores independientes documentaron 4 hallazgos.

## Exportación

Archivo: modelo.json; formato: nexus-modelo-tabular-json-v1; SHA-256: 6961df1abf861e448aad3b001b67e11a2064584d23a736ac91aa51c89ec9010a.
Modelo ajustado: modelo.joblib; código de reproducción: reproducir.py; dependencias: requirements.txt.
El JSON es data-only. Joblib es serialización ejecutable: cargue únicamente este artefacto local generado por NEXUS.

## Supervisión y procesamiento

Motor: planificador_local_determinista.
La interpretación offline usa coincidencias explicables; no invocó NVIDIA Nemotron.

## Entrega

Directorio: `caso_prueba_01/resultados/dc655931a4274b61`.
Archivos publicados: ['informe_csv.json', 'informe_csv.md', 'modelo.json', 'modelo.joblib', 'reproducir.py', 'requirements.txt', 'comparacion_modelos.png', 'auditoria.json', 'decisiones_agentes.json', 'configuracion_experimento.json', 'tiempos_ejecucion.json', 'README_resultados.md'].

## Configuración y versiones

Semilla: 42; presupuesto de experimentos: 5; versiones: python 3.14.10, numpy 2.5.5, pandas 3.1.2, scikit_learn 1.10.0, joblib 1.6.0

