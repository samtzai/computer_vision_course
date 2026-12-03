"""Rutas del repositorio, independientes del directorio desde el que se ejecute el script.

Todas las prácticas deben construir sus rutas con estas funciones:

>>> data_path("color", "barrio_sesamo.jpg")      # .../data/color/barrio_sesamo.jpg
>>> output_dir("exercise_02")                    # .../outs/exercise_02 (se crea si no existe)
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
# La variable de entorno CV_OUTS_DIR permite redirigir las salidas (se usa en los tests).
OUTS_DIR = Path(os.environ.get("CV_OUTS_DIR", REPO_ROOT / "outs"))


def data_path(*parts: str) -> Path:
    """Devuelve la ruta absoluta de un fichero dentro de ``data/``.

    Lanza ``FileNotFoundError`` con un mensaje claro si el fichero no existe.
    """
    path = DATA_DIR.joinpath(*parts)
    if not path.exists():
        raise FileNotFoundError(f"No se encuentra el fichero de datos: {path}")
    return path


def output_dir(exercise: str) -> Path:
    """Devuelve (y crea) la carpeta de salida ``outs/<exercise>``.

    ``exercise`` puede ser el nombre de la práctica (``"exercise_03"``) o ``__file__``
    de un script dentro de ``src/exercise_XX/``.
    """
    name = Path(exercise).parent.name if exercise.endswith(".py") else exercise
    folder = OUTS_DIR / name
    folder.mkdir(parents=True, exist_ok=True)
    return folder
