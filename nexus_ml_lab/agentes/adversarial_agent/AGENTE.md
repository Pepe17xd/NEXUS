# Adversarial Agent

- Estado: funcional para auditoría de datos y estimadores provistos.
- Responsabilidad: buscar duplicación/fuga del objetivo, medir disparidad descriptiva entre grupos y exponer API para brecha de generalización y perturbación numérica controlada.
- Contrato: recibe CSV/columnas o un estimador scikit-learn y datos de evaluación en la API; devuelve `ResultadoAgente` con evidencias descriptivas y métricas controladas.
- Herramientas permitidas: lectura de CSV local limitada; métodos `score` de un estimador scikit-learn recibido por la API.
- Restricciones: no entrena modelos, no infiere sesgo causal y no afirma robustez si no recibió un modelo. Su análisis se ejecuta como tarea separada de Bug Hunter.
- Pruebas: `tests/test_adversarial.py` valida fugas, disparidades y métricas controladas; los resultados documentan las perturbaciones y grupos comparados.

