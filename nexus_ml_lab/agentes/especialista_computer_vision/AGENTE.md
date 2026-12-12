# Especialista en Computer Vision

- Estado: funcional como auditor de corpus de imágenes.
- Responsabilidad: detectar archivos dañados, modos de color y muestras que exceden límites.
- Contrato: herramienta `auditar_corpus_imagenes(directorio_imagenes)`; salida `ResultadoAgente` con conteos, hallazgos y rutas relativas como evidencia.
- Herramientas permitidas: Pillow para leer metadatos/verificar archivos dentro del proyecto, con límites de bytes, píxeles y cantidad.
- Restricciones: no clasifica, detecta objetos, hace OCR ni modifica imágenes; no recorre enlaces simbólicos.
- Pruebas: `tests/test_especialidades.py::test_computer_vision_verifica_imagenes_y_omite_archivos_corruptos` y `test_computer_vision_rechaza_directorio_fuera_del_proyecto`.
