# Especialista en Reinforcement Learning

- Estado: funcional para Q-learning tabular en GridWorld.
- Responsabilidad: entrenar y evaluar una política en un entorno determinista interno.
- Contrato: herramienta `entrenar_q_learning_gridworld(episodios, tamanio_grilla, pasos_maximos, semilla)`; salida `ResultadoAgente` con tasa de éxito y evidencia.
- Herramientas permitidas: NumPy; máximo 1 000 episodios, grilla 10x10 y 500 pasos por episodio.
- Restricciones: solo el GridWorld integrado; no ejecuta entornos ni simuladores del usuario.
- Pruebas: `tests/test_especialidades.py::test_reinforcement_learning_es_reproducible_y_respeta_presupuesto`.
