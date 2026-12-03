"""Tests for the shared helpers in src/utils."""

import numpy as np
import pytest

from src.utils import (
    DATA_DIR,
    OUTS_DIR,
    REPO_ROOT,
    data_path,
    load_image,
    output_dir,
    save_image,
    show_image,
    show_images,
)
from src.utils.cli import run, wait_for_user
from src.utils.viz import DPI, is_interactive


def test_paths_point_to_the_repo():
    assert (REPO_ROOT / "pyproject.toml").is_file()
    assert DATA_DIR == REPO_ROOT / "data"
    assert OUTS_DIR != REPO_ROOT / "outs"  # redirected to a temporary folder in the tests
    assert data_path("color", "barrio_sesamo.jpg").is_file()


def test_data_path_clear_error():
    with pytest.raises(FileNotFoundError, match="Data file not found"):
        data_path("does_not_exist.png")


def test_output_dir_from_file(tmp_path):
    assert output_dir("src/exercise_03/t01_x.py") == OUTS_DIR / "exercise_03"
    assert (OUTS_DIR / "exercise_03").is_dir()


def test_load_and_save_image(tmp_path):
    img = load_image(data_path("color", "flor.jpg"))
    assert img.ndim == 3 and img.shape[2] == 3 and img.dtype == np.uint8
    gray = load_image(data_path("color", "flor.jpg"), as_gray=True)
    assert gray.ndim == 2 and gray.max() <= 1.0
    target = save_image(tmp_path / "sub" / "gray.png", gray)
    assert target.is_file()
    save_image(tmp_path / "mask.png", gray > 0.5)


def test_load_rgba_image_returns_rgb():
    img = load_image(data_path("mascaras", "logo_ehu.png"))
    assert img.shape[2] == 3


def test_show_image_saves_figure(tmp_path):
    assert not is_interactive()
    assert DPI == 150
    target = tmp_path / "fig.png"
    show_image(np.zeros((10, 10)), "t", save_figure=True, figure_save_path=target)
    assert target.is_file()


@pytest.mark.parametrize("n_row,n_col", [(1, 1), (1, 3), (3, 1), (2, 2)])
def test_show_images_grids(n_row, n_col):
    imgs = [np.zeros((5, 5)), None, np.ones((5, 5, 3))]
    show_images(imgs, ["a", "b", "c"], n_row, n_col)


def test_show_images_errors():
    with pytest.raises(ValueError):
        show_images([np.zeros((2, 2))], ["a", "b"], 1, 1)
    with pytest.raises(ValueError):
        show_images([np.zeros((2, 2))], ["a"], 0, 1)
    with pytest.raises(ValueError):
        show_image(np.zeros((2, 2)), save_figure=True)


def test_cli_runs_and_lists(capsys):
    calls = []
    tests = {"one": lambda: calls.append(1), "two": lambda: calls.append(2)}
    run(tests, defaults=["one"], argv=[])
    run(tests, argv=["--test", "all"])
    run(tests, argv=["--list"])
    assert calls == [1, 1, 2]
    with pytest.raises(SystemExit):
        run(tests, argv=["--test", "three"])
    wait_for_user()  # must not block without a terminal
