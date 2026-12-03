"""Repository paths, independent of the directory the script is launched from.

Every practice must build its paths with these functions:

>>> data_path("color", "barrio_sesamo.jpg")      # .../data/color/barrio_sesamo.jpg
>>> output_dir("exercise_02")                    # .../outs/exercise_02 (created if missing)
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
# The CV_OUTS_DIR environment variable redirects the outputs (used by the tests).
OUTS_DIR = Path(os.environ.get("CV_OUTS_DIR", REPO_ROOT / "outs"))


def data_path(*parts: str) -> Path:
    """Return the absolute path of a file inside ``data/``.

    Raises ``FileNotFoundError`` with a clear message if the file does not exist.
    """
    path = DATA_DIR.joinpath(*parts)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    return path


def output_dir(exercise: str) -> Path:
    """Return (and create) the output folder ``outs/<exercise>``.

    ``exercise`` can be the practice name (``"exercise_03"``) or the ``__file__`` of a
    script inside ``src/exercise_XX/``.
    """
    name = Path(exercise).parent.name if exercise.endswith(".py") else exercise
    folder = OUTS_DIR / name
    folder.mkdir(parents=True, exist_ok=True)
    return folder
