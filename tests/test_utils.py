import numpy as np
import pytest

from src.utils import (
    DATA_DIR,
    OUTS_DIR,
    REPO_ROOT,
    cargar_imagen,
    data_path,
    guardar_imagen,
    output_dir,
    visualizar_imagen,
    visualizar_imagenes,
)
from src.utils.cli import ejecutar, esperar_usuario
from src.utils.viz import DPI, es_interactivo


def test_paths_apuntan_al_repo():
    assert (REPO_ROOT / "pyproject.toml").is_file()
    assert DATA_DIR == REPO_ROOT / "data"
    assert OUTS_DIR != REPO_ROOT / "outs"  # redirigido a una carpeta temporal en los tests
    assert data_path("color", "barrio_sesamo.jpg").is_file()


def test_data_path_error_claro():
    with pytest.raises(FileNotFoundError, match="No se encuentra"):
        data_path("no_existe.png")


def test_output_dir_desde_file(tmp_path):
    assert output_dir("src/exercise_03/t01_x.py") == OUTS_DIR / "exercise_03"
    assert (OUTS_DIR / "exercise_03").is_dir()


def test_cargar_y_guardar_imagen(tmp_path):
    img = cargar_imagen(data_path("color", "flor.jpg"))
    assert img.ndim == 3 and img.shape[2] == 3 and img.dtype == np.uint8
    gris = cargar_imagen(data_path("color", "flor.jpg"), as_gray=True)
    assert gris.ndim == 2 and gris.max() <= 1.0
    destino = guardar_imagen(tmp_path / "sub" / "gris.png", gris)
    assert destino.is_file()
    guardar_imagen(tmp_path / "mask.png", gris > 0.5)


def test_cargar_imagen_rgba_devuelve_rgb():
    img = cargar_imagen(data_path("mascaras", "logo_ehu.png"))
    assert img.shape[2] == 3


def test_visualizar_guarda_figura(tmp_path):
    assert not es_interactivo()
    assert DPI == 150
    destino = tmp_path / "fig.png"
    visualizar_imagen(np.zeros((10, 10)), "t", save_figure=True, figure_save_path=destino)
    assert destino.is_file()


@pytest.mark.parametrize("n_row,n_col", [(1, 1), (1, 3), (3, 1), (2, 2)])
def test_visualizar_imagenes_rejillas(n_row, n_col):
    imgs = [np.zeros((5, 5)), None, np.ones((5, 5, 3))]
    visualizar_imagenes(imgs, ["a", "b", "c"], n_row, n_col)


def test_visualizar_imagenes_errores():
    with pytest.raises(ValueError):
        visualizar_imagenes([np.zeros((2, 2))], ["a", "b"], 1, 1)
    with pytest.raises(ValueError):
        visualizar_imagenes([np.zeros((2, 2))], ["a"], 0, 1)
    with pytest.raises(ValueError):
        visualizar_imagen(np.zeros((2, 2)), save_figure=True)


def test_cli_ejecuta_y_lista(capsys):
    llamadas = []
    tests = {"uno": lambda: llamadas.append(1), "dos": lambda: llamadas.append(2)}
    ejecutar(tests, por_defecto=["uno"], argv=[])
    ejecutar(tests, argv=["--test", "all"])
    ejecutar(tests, argv=["--list"])
    assert llamadas == [1, 1, 2]
    with pytest.raises(SystemExit):
        ejecutar(tests, argv=["--test", "tres"])
    esperar_usuario()  # no debe bloquear sin terminal
