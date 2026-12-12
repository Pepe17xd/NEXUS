# Especialista en Deep Learning

- Estado: funcional con alcance de MLP tabular CPU.
- Responsabilidad: medir un modelo neuronal MLP de dos capas ocultas en un conjunto tabular acotado.
- Contrato: herramienta `entrenar_mlp_tabular(csv, columna_objetivo)`; salida `ResultadoAgente` con métricas, convergencia, iteraciones y evidencia.
- Herramientas permitidas: NumPy/scikit-learn ya instalados; máximo 10 000 filas y 50 predictores numéricos.
- Restricciones: arquitectura fija (32, 16), semilla fija, CPU, sin PyTorch/CUDA, sin persistir el estimador. No representa entrenamiento profundo de gran escala.
- Pruebas: `tests/test_especialidades.py::test_deep_learning_entrena_mlp_de_dos_capas_y_devuelve_iteraciones`.
