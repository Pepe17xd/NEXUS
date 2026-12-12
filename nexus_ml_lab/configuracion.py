"""Configuración local, límites y rutas confinadas al espacio de trabajo."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DIRECTORIOS_IGNORADOS = frozenset({".git", ".venv", ".aws", ".codex", ".agents", ".nexus_ml_lab", "__pycache__"})
NOMBRES_SENSIBLES = frozenset({".env", ".env.local", "credentials", "id_rsa", "id_ed25519", "secrets.yml"})
EXTENSIONES_DOCUMENTO = frozenset({".md", ".txt", ".rst"})


@dataclass(frozen=True, slots=True)
class Configuracion:
    """Configuración inmutable para una ejecución."""

    raiz: Path
    max_tareas: int = 8
    max_intentos: int = 2
    max_segundos: float = 30.0
    max_agentes_concurrentes: int = 2
    max_bytes_archivo: int = 1_000_000
    max_archivos: int = 300
    max_filas_csv: int = 100_000

    def __post_init__(self) -> None:
        object.__setattr__(self, "raiz", self.raiz.expanduser().resolve())
        if (
            self.max_tareas < 1
            or self.max_intentos < 1
            or self.max_segundos <= 0
            or not 1 <= self.max_agentes_concurrentes <= 4
        ):
            raise ValueError("Los límites de ejecución deben ser positivos.")
        if self.max_intentos > 3:
            raise ValueError("El máximo de reintentos es 3.")
        if min(self.max_bytes_archivo, self.max_archivos, self.max_filas_csv) < 1:
            raise ValueError("Los límites de archivos, bytes y filas deben ser positivos.")

    @property
    def directorio_datos(self) -> Path:
        return self.raiz / ".nexus_ml_lab"

    def ruta_confinada(self, valor: str | Path, *, debe_existir: bool = True) -> Path:
        """Resuelve una ruta dentro del proyecto y rechaza enlaces fuera de él."""
        ruta = Path(valor)
        if not ruta.is_absolute():
            ruta = self.raiz / ruta
        resuelta = ruta.resolve(strict=debe_existir)
        try:
            resuelta.relative_to(self.raiz)
        except ValueError as error:
            raise PermissionError("La ruta debe permanecer dentro del espacio de trabajo.") from error
        if debe_existir and not resuelta.is_file():
            raise ValueError("La ruta indicada no es un archivo regular.")
        relativo = resuelta.relative_to(self.raiz)
        if any(parte in DIRECTORIOS_IGNORADOS for parte in relativo.parts):
            raise PermissionError("El acceso a ese directorio está bloqueado.")
        if resuelta.name.lower() in NOMBRES_SENSIBLES or resuelta.name.lower().startswith(".env"):
            raise PermissionError("El acceso a archivos de credenciales está bloqueado.")
        if debe_existir and resuelta.stat().st_size > self.max_bytes_archivo:
            raise ValueError(f"El archivo supera el límite de {self.max_bytes_archivo} bytes.")
        return resuelta

    def directorio_confinado(self, valor: str | Path, *, debe_existir: bool = True) -> Path:
        """Resuelve un directorio de entrada dentro del proyecto y bloquea zonas privadas."""
        ruta = Path(valor)
        if not ruta.is_absolute():
            ruta = self.raiz / ruta
        resuelta = ruta.resolve(strict=debe_existir)
        try:
            relativo = resuelta.relative_to(self.raiz)
        except ValueError as error:
            raise PermissionError("El directorio debe permanecer dentro del espacio de trabajo.") from error
        if any(parte in DIRECTORIOS_IGNORADOS for parte in relativo.parts):
            raise PermissionError("El acceso a ese directorio está bloqueado.")
        if any(parte.lower() in NOMBRES_SENSIBLES or parte.lower().startswith(".env") for parte in relativo.parts):
            raise PermissionError("El acceso a directorios sensibles está bloqueado.")
        if debe_existir and not resuelta.is_dir():
            raise ValueError("La ruta indicada no es un directorio.")
        return resuelta

    def crear_experimento(self, id_ejecucion: str) -> Path:
        """Crea un espacio privado e independiente para una ejecución."""
        base = self.directorio_datos / "experimentos"
        if self.directorio_datos.is_symlink() or base.is_symlink():
            raise PermissionError("El directorio interno de NEXUS no puede ser un enlace simbólico.")
        base.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            base.resolve().relative_to(self.raiz)
        except ValueError as error:
            raise PermissionError("El directorio de experimentos debe permanecer en el proyecto.") from error
        experimento = base / id_ejecucion
        experimento.mkdir(mode=0o700, exist_ok=False)
        try:
            os.chmod(base, 0o700)
            os.chmod(experimento, 0o700)
        except OSError:
            pass
        return experimento
