"""Lectura y escritura de imágenes."""

from pathlib import Path

import numpy as np
import skimage.io
import skimage.util


def cargar_imagen(nombre_fichero: str | Path, as_gray: bool = False) -> np.ndarray:
    """Carga una imagen desde disco como ``numpy.ndarray``.

    :param nombre_fichero: ruta del fichero.
    :param as_gray: si es ``True`` devuelve una imagen 2D en niveles de gris (float en [0, 1]).
    """
    imagen = skimage.io.imread(nombre_fichero, as_gray=as_gray)
    # Algunas imágenes PNG traen canal alfa (RGBA); nos quedamos con RGB.
    if not as_gray and imagen.ndim == 3 and imagen.shape[2] == 4:
        imagen = imagen[:, :, :3]
    return imagen


def guardar_imagen(nombre_fichero: str | Path, imagen: np.ndarray) -> Path:
    """Guarda una imagen creando la carpeta de destino si no existe.

    Las imágenes float se convierten a ``uint8`` y las booleanas a 0/255.
    """
    nombre_fichero = Path(nombre_fichero)
    nombre_fichero.parent.mkdir(parents=True, exist_ok=True)
    if imagen.dtype == bool:
        imagen = imagen.astype(np.uint8) * 255
    elif np.issubdtype(imagen.dtype, np.floating):
        imagen = skimage.util.img_as_ubyte(np.clip(imagen, 0.0, 1.0))
    skimage.io.imsave(nombre_fichero, imagen, check_contrast=False)
    return nombre_fichero
