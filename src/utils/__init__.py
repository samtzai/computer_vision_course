"""Utilidades comunes de las prácticas: rutas, lectura/escritura de imágenes y visualización."""

from src.utils.io import cargar_imagen, guardar_imagen
from src.utils.paths import DATA_DIR, OUTS_DIR, REPO_ROOT, data_path, output_dir
from src.utils.viz import mostrar, visualizar_imagen, visualizar_imagenes

__all__ = [
    "DATA_DIR",
    "OUTS_DIR",
    "REPO_ROOT",
    "cargar_imagen",
    "data_path",
    "guardar_imagen",
    "mostrar",
    "output_dir",
    "visualizar_imagen",
    "visualizar_imagenes",
]
