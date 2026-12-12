# Entrega oficial NEXUS ML LAB

Proyecto `b09869826071a47640d13e91`, ejecución `eded14d691ae40b2`. Las auditorías independientes aprobaron esta entrega.

`modelo_final.joblib` solo debe cargarse si el manifiesto SHA-256 de esta entrega coincide. Joblib puede ejecutar código al deserializar; no sustituya el archivo por un modelo de terceros.

Para inferencia, coloque el CSV dentro del proyecto y ejecute:

```sh
python predecir.py --csv nuevo.csv --salida predicciones.csv
```

El pipeline acepta faltantes y categorías no observadas, valida tipos y columnas requeridas, ignora columnas adicionales y no sobrescribe resultados existentes.

Para reproducir el entrenamiento, ejecute `python reproducir.py --csv ruta/al/dataset.csv`.
