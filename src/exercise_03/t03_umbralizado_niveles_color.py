"""Práctica 3 · Umbralizado en color y modelos de color (t03_umbralizado_niveles_color.py).

Grupo: ________    Integrantes: ________________________________

Modelos de color RGB, HSV y CIELab y segmentación por umbrales en cada canal.

Cómo ejecutarlo:
    uv run python -m src.exercise_03.t03_umbralizado_niveles_color --list
    uv run python -m src.exercise_03.t03_umbralizado_niveles_color --test do_test12

Responde a cada pregunta en su bloque ``Respuesta:``.
Las figuras se guardan en ``outs/exercise_03/``.
"""

import numpy as np
import skimage.color

from src.utils import cargar_imagen, data_path, output_dir, visualizar_imagen, visualizar_imagenes
from src.utils.cli import ejecutar, esperar_usuario

file_bodegon = data_path("color", "bodegon.png")
file_manzanas = data_path("color", "Manzanas.jpg")

output_folder = output_dir(__file__)


def _canales_rgb(img_in):
    return img_in[:, :, 0], img_in[:, :, 1], img_in[:, :, 2]


def do_test09():
    """Canales RGB por separado.

    Ejercicio P03.09
    TODO:
        Comenta qué hace el código. ¿Por qué cada canal aparece en gris en la primera figura?
        Guarda la mejor imagen en outs/exercise_03/fig_test09.png

    Respuesta:
        (Escribe aquí tu respuesta.)
    """
    img_in = cargar_imagen(file_manzanas)
    canal_r, canal_g, canal_b = _canales_rgb(img_in)
    visualizar_imagenes(
        [img_in, None, None, canal_r, canal_g, canal_b],
        ["Orig", "", "", "R", "G", "B"],
        3,
        2,
    )

    imagen_r = img_in.copy()
    imagen_g = img_in.copy()
    imagen_b = img_in.copy()
    imagen_r[:, :, (1, 2)] = 0
    imagen_g[:, :, (0, 2)] = 0
    imagen_b[:, :, (0, 1)] = 0
    visualizar_imagenes(
        [img_in, None, None, imagen_r, imagen_g, imagen_b],
        ["Orig", "", "", "R", "G", "B"],
        3,
        2,
    )


def do_test10():
    """Modelo de color HSV.

    Ejercicio P03.10
    TODO:
        ¿Qué ocurre en el canal de tono (H) en la manzana roja? ¿Por qué?
        Pista: el tono es un ángulo.
        Guarda la mejor imagen en outs/exercise_03/fig_test10.png

    Respuesta:
        (Escribe aquí tu respuesta.)
    """
    img_in = cargar_imagen(file_manzanas)
    img_hsv = skimage.color.rgb2hsv(img_in)
    visualizar_imagenes(
        [img_in, None, None, img_hsv[:, :, 0], img_hsv[:, :, 1], img_hsv[:, :, 2]],
        ["Orig", "", "", "H", "S", "V"],
        3,
        2,
    )


def do_test11():
    """Modelo de color CIELab.

    Ejercicio P03.11
    TODO:
        Explica lo que aparece en los canales L, a y b y por qué.
        Guarda la mejor imagen en outs/exercise_03/fig_test11.png

    Respuesta:
        (Escribe aquí tu respuesta.)
    """
    img_in = cargar_imagen(file_manzanas)
    img_lab = skimage.color.rgb2lab(img_in)
    visualizar_imagenes(
        [img_in, None, None, img_lab[:, :, 0], img_lab[:, :, 1], img_lab[:, :, 2]],
        ["Orig", "", "", "L", "a", "b"],
        3,
        2,
        rescale_colors=False,
    )


def do_test12():
    """Segmentación de la manzana mediante umbrales en Lab.

    Ejercicio P03.12
    TODO:
        Ajusta los valores de threshold para segmentar la manzana roja.
        Presta atención al uso de operaciones lógicas al combinar varios umbrales.
        Guarda la mejor imagen en outs/exercise_03/fig_test12.png

    Respuesta:
        (Indica los umbrales elegidos y justifícalos.)
    """
    img_in = cargar_imagen(file_manzanas)
    img_lab = skimage.color.rgb2lab(img_in)
    canal_l, canal_a, canal_b = img_lab[:, :, 0], img_lab[:, :, 1], img_lab[:, :, 2]

    th_l_max, th_l_min = 100, 0
    th_a_max, th_a_min = 0, -70
    th_b_max, th_b_min = 70, -70

    seg_l = np.logical_and(canal_l < th_l_max, canal_l > th_l_min)
    seg_a = np.logical_and(canal_a < th_a_max, canal_a > th_a_min)
    seg_b = np.logical_and(canal_b < th_b_max, canal_b > th_b_min)
    imagen_segmentada = np.logical_and(np.logical_and(seg_a, seg_b), seg_l)
    visualizar_imagenes(
        [img_in, None, imagen_segmentada, canal_l, canal_a, canal_b],
        ["Orig", "", "Segmentada", "L", "a", "b"],
        3,
        2,
        rescale_colors=False,
    )
    visualizar_imagen(imagen_segmentada, "Máscara de la manzana")


def do_test13():
    """Segmentación de una fruta del bodegón.

    Ejercicio P03.13
    TODO:
        Con la imagen del bodegón (file_bodegon), selecciona una fruta y segméntala en al
        menos dos modelos de color. ¿Con qué modelo de color se segmenta mejor? ¿Por qué?
        Guarda la imagen en outs/exercise_03/fig_test13_XXX.png

    Respuesta:
        (Escribe aquí tu respuesta.)
    """


TESTS = {f.__name__: f for f in (do_test09, do_test10, do_test11, do_test12, do_test13)}

if __name__ == "__main__":
    ejecutar(TESTS, por_defecto=["do_test09"])
    esperar_usuario()
