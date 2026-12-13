# Ingeniero de Machine Learning

- Estado: funcional para baseline numérico, laboratorio CSV supervisado y proyectos autónomos CSV.
- Responsabilidad: perfilar el dataset, detectar el tipo de problema, preparar variables y seleccionar modelos mediante validación cruzada.
- Contrato Beta 1.0: herramienta ejecutar_laboratorio_csv con CSV, objetivo opcional resuelto por la sesión, confirmación, grupo, presupuesto y semilla. Devuelve `ResultadoAgente` y guarda perfil, métricas y metadatos en el experimento.
- Herramientas permitidas: lectura de CSV confinado al proyecto, pipelines y estimadores Scikit-learn conocidos, exportación JSON data-only y joblib del pipeline entrenado.
- Algoritmos: regresión logística o lineal, árboles, Random Forest, Gradient Boosting, KNN y MLP. Los candidatos se filtran por dimensiones y tamaño; el presupuesto limita la cantidad de experimentos.
- Preprocesamiento: imputación, `MinMaxScaler(clip=True)` y codificación dentro de Pipeline. Selección de columnas y límites se ajustan con train; la validación cruzada reajusta cada transformación dentro de cada fold.
- Evaluación: CV sobre train para seleccionar. El modelo elegido se ajusta con train y se evalúa una sola vez en el holdout.
- Exportación: `modelo.json` conserva estados de transformadores/estimador como datos; `modelo.joblib` conserva el pipeline entrenado; `reproducir.py` y `requirements.txt` repiten candidatos, CV y holdout. Los artefactos tienen hashes y permisos restringidos. NEXUS no ofrece todavía un comando para cargar y predecir desde ellos.
- Límites: máximo 20 000 filas de ajuste, 24 candidatos, presupuesto de tiempo configurado y 30 categorías por variable. No modifica el CSV ni ejecuta código del usuario.
- Auditorías: Bug Hunter y Adversarial Agent inspeccionan datos/robustez de forma independiente y no alteran el modelo. Evaluador recalcula métricas, particiones, ganador CV e integridad; Revisor inspecciona el script por AST.
- Pruebas: tests/test_laboratorio_csv.py y tests/test_especialidades.py.
