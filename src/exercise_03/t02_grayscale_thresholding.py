"""Práctica 3 · Umbralizado en niveles de gris (t02_umbralizado_niveles_gris.py).

Grupo: ________    Integrantes: ________________________________

Umbral manual, umbral de Otsu y umbral local (adaptativo).

Cómo ejecutarlo:
    uv run python -m src.exercise_03.t02_umbralizado_niveles_gris --list
    uv run python -m src.exercise_03.t02_umbralizado_niveles_gris --test do_test06

Responde a cada pregunta en su bloque ``Respuesta:``.
Las figuras se guardan en ``outs/exercise_03/``.
"""

import numpy as np
from skimage.filters import threshold_local, threshold_otsu

from src.utils import cargar_imagen, data_path, output_dir, visualizar_imagen
from src.utils.cli import ejecutar, esperar_usuario

file_7seg = data_path("histograma", "Segmentos7.jpg")
file_sudoku = data_path("morfologicos", "sudoku.jpg")

output_folder = output_dir(__file__)


def cargar_7segmentos() -> np.ndarray:
    """Carga la imagen del display de 7 segmentos en gris, con valores 0-255."""
    img = cargar_imagen(file_7seg)
    if img.ndim == 3:
        img = img[:, :, 0]  # nos quedamos sólo con el canal 0
    return img.astype(float)


def do_test05():
    """Umbralizado manual.

    Ejercicio P03.05
    TODO:
        Comenta qué hace el código. Observa el efecto de variar th_value.
        Guarda la mejor imagen en outs/exercise_03/fig_test05.png

    Respuesta:
        (Escribe aquí tu respuesta.)
    """
    img_in = cargar_7segmentos()
    visualizar_imagen(img_in, "7 segmentos")

    th_value = 10
    binary_image = img_in > th_value
    visualizar_imagen(binary_image, f"7 segmentos binarizada con threshold {th_value:.2f}")


def do_test06():
    """Umbralizado de Otsu.

    Ejercicio P03.06
    TODO:
        Comenta qué hace el código. ¿Cómo elige Otsu el umbral a partir del histograma?
        Guarda la mejor imagen en outs/exercise_03/fig_test06.png

    Respuesta:
        (Escribe aquí tu respuesta.)
    """
    img_in = cargar_7segmentos()
    visualizar_imagen(img_in, "7 segmentos")

    th_value_otsu = threshold_otsu(img_in)
    binary_image = img_in > th_value_otsu
    visualizar_imagen(
        binary_image, f"7 segmentos binarizada con threshold otsu {th_value_otsu:.2f}"
    )


def do_test07():
    """Umbralizado local (adaptativo).

    Ejercicio P03.07
    TODO:
        Comenta qué hace el código y el efecto de block_size y offset.
        Visualiza y guarda la imagen local_thresh. ¿Qué representa?
        Guarda la mejor imagen en outs/exercise_03/fig_test07.png

    Respuesta:
        (Escribe aquí tu respuesta.)
    """
    img_in = cargar_7segmentos()
    visualizar_imagen(img_in, "7 segmentos")

    local_thresh = threshold_local(img_in, block_size=101, offset=10)
    binary_local = img_in > local_thresh
    visualizar_imagen(binary_local, "7 segmentos binarizada con threshold local")


def do_test08():
    """Segmentación de los dígitos del sudoku.

    Ejercicio P03.08
    TODO:
        Con la imagen sudoku.jpg (file_sudoku) y los métodos anteriores, segmenta la imagen
        lo mejor posible para separar los dígitos del fondo.
        Explica las ventajas e inconvenientes de cada método.
        Guarda la mejor imagen en outs/exercise_03/fig_test08.png

    Respuesta:
        (Escribe aquí tu respuesta.)
    """


TESTS = {f.__name__: f for f in (do_test05, do_test06, do_test07, do_test08)}

if __name__ == "__main__":
    ejecutar(TESTS, por_defecto=["do_test05"])
    esperar_usuario()
