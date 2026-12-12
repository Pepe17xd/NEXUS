# Bug Hunter

- Estado: funcional.
- Responsabilidad: detectar patrones de riesgo en AST Python, errores de sintaxis, especificaciones/versiones declaradas y problemas comunes de calidad/fuga en datos tabulares.
- Contrato: recibe selección de archivos del proyecto o un CSV y columna objetivo; devuelve `ResultadoAgente` con códigos, severidad, evidencias o métricas.
- Herramientas permitidas: lectura acotada de `.py`, TOML y requisitos; lectura CSV con límite de tamaño y filas.
- Restricciones: análisis estático heurístico; no ejecuta el código auditado ni instala paquetes. Cada hallazgo incluye archivo/línea o medición tabular.
- Pruebas: `tests/test_bug_hunter.py` cubre AST, dependencias y datos. La evidencia apunta a archivo/línea o a una medición reproducible.

