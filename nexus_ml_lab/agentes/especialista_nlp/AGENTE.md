# Especialista en NLP

- Estado: funcional para clasificación de texto con TF-IDF.
- Responsabilidad: medir un baseline supervisado sobre una columna de texto y una etiqueta.
- Contrato: herramienta `clasificar_texto_tfidf(csv, columna_texto, columna_objetivo)`; salida `ResultadoAgente` con métricas holdout y evidencia sin texto bruto.
- Herramientas permitidas: scikit-learn local y CSV confinado; máximo 10 000 ejemplos, 10 000 features y truncamiento de cada texto a 10 000 caracteres.
- Restricciones: TF-IDF y LogisticRegression; no descarga modelos ni envía el corpus a NVIDIA.
- Pruebas: `tests/test_especialidades.py::test_nlp_entrena_tfidf_sin_exponer_textos_del_dataset`.
