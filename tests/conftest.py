"""Shared configuration: no-window backend and figures closed after each test."""

import os
import tempfile

os.environ.setdefault("MPLBACKEND", "Agg")
# Test figures must not pollute the repository's outs/ folder
os.environ.setdefault("CV_OUTS_DIR", tempfile.mkdtemp(prefix="cv_outs_"))

import matplotlib  # noqa: E402

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")
