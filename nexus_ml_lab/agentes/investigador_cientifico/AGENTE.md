# Investigador científico

- Estado: funcional con alcance local.
- Responsabilidad: recuperar pasajes relacionados de Markdown, texto o RST en el espacio de trabajo y citarlos por archivo/línea.
- Contrato: recibe consulta y lista de fuentes `Solicitud`; devuelve `ResultadoAgente` con estado, pasajes citados y métricas de búsqueda.
- Herramientas permitidas: lectura limitada del corpus local, con exclusión de credenciales y directorios privados.
- Restricciones: búsqueda léxica; no consulta Internet, no verifica calidad de publicaciones ni sintetiza afirmaciones sin fuente.
- Pruebas: `tests/test_investigador.py` valida citas, límites y resultado sin evidencia; la evidencia contiene ruta y líneas del documento.

