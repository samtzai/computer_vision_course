"""Configuración común: backend sin ventanas y figuras cerradas tras cada test."""

import os
import tempfile

os.environ.setdefault("MPLBACKEND", "Agg")
# Las figuras de los tests no deben ensuciar outs/ del repositorio
os.environ.setdefault("CV_OUTS_DIR", tempfile.mkdtemp(prefix="cv_outs_"))

import matplotlib  # noqa: E402

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _cerrar_figuras():
    yield
    plt.close("all")
