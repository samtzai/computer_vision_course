"""Práctica 4 · Filtrado espacial (t01_filtrado_espacial.py).

Grupo: ________    Integrantes: ________________________________

Convolución, filtros de suavizado lineales (media, gaussiano) y no lineales (mediana),
realce (unsharp masking), gradiente (Sobel), Canny y Frangi.

Cómo ejecutarlo:
    uv run python -m src.exercise_04.t01_filtrado_espacial --list
    uv run python -m src.exercise_04.t01_filtrado_espacial --test do_test_gradiente_imagen

Responde a cada pregunta en su bloque ``Respuesta:``.
Las figuras se guardan en ``outs/exercise_04/``.
"""

import numpy as np
import scipy.ndimage
import skimage.color
import skimage.filters

from src.utils import cargar_imagen, data_path, output_dir, visualizar_imagen, visualizar_imagenes
from src.utils.cli import ejecutar, esperar_usuario

file_mariposa = data_path("morfologicos", "mariposa.jpg")
file_mariposa_noisy = data_path("morfologicos", "mariposa_noisy.jpg")
file_sudoku = data_path("morfologicos", "sudoku.jpg")
file_windows = data_path("morfologicos", "windows.jpg")

# TODO (do_test_frangi): elige una imagen con estructuras finas (vasos, grietas, cables...)
FICHERO_FRANGI = "morfologicos/windows.jpg"

output_folder = output_dir(__file__)

# Núcleos de Sobel (normalizados como en skimage.filters.sobel_h / sobel_v)
SOBEL_H = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]]) / 4.0
SOBEL_V = SOBEL_H.T


def add_noise_to_image(noise_typ, image):
    """Añade ruido a una imagen float en [0, 1]: "gauss", "s&p", "poisson" o "speckle"."""
    rng = np.random.default_rng()
    image_shape = image.shape
    is_color = image.ndim == 3

    if noise_typ == "gauss":
        mean = 0
        var = 0.1
        sigma = var**0.5
        if is_color:
            row, col, ch = image_shape
            gauss = rng.normal(mean, sigma, (row, col, ch))
        else:
            row, col = image_shape
            gauss = rng.normal(mean, sigma, (row, col))
        noisy = image + gauss
        return noisy

    elif noise_typ == "s&p":
        s_vs_p = 0.5
        amount = 0.01
        out = np.copy(image)

        # Salt mode
        num_salt = np.ceil(amount * image.size * s_vs_p)
        coords = tuple(rng.integers(0, i, int(num_salt)) for i in image.shape)
        out[coords] = 1

        # Pepper mode
        num_pepper = np.ceil(amount * image.size * (1.0 - s_vs_p))
        coords = tuple(rng.integers(0, i, int(num_pepper)) for i in image.shape)
        out[coords] = 0
        return out

    elif noise_typ == "poisson":
        vals = len(np.unique(image))
        vals = 2 ** np.ceil(np.log2(vals))
        noisy = rng.poisson(image * vals) / float(vals)
        return noisy

    elif noise_typ == "speckle":
        if is_color:
            row, col, ch = image_shape
            gauss = rng.normal(0.0, 1.0, (row, col, ch))
        else:
            row, col = image_shape
            gauss = rng.normal(0.0, 1.0, (row, col))
        noisy = image + image * gauss
        return noisy

    raise ValueError(f"Tipo de ruido desconocido: {noise_typ}")


def do_test_efectos_filtros_lineales():
    """Filtros lineales por correlación: media cuadrada, media en cruz y borde horizontal.

    Ejercicio P04.01
    TODO:
        Ejecuta el código y explica el efecto de cada filtro (A, B y C) sobre la imagen.
        ¿Por qué los filtros A y B se dividen por la suma de sus coeficientes y el C no?

    Respuesta:
        (Escribe aquí tu respuesta.)
    """
    img_in = cargar_imagen(file_mariposa_noisy)
    # Pasamos a nivel de gris (se puede aplicar también en color o en el canal L)
    img_gray = skimage.color.rgb2gray(img_in)

    # Filtro de media cuadrado
    filtro_a = np.ones((3, 3))
    filtro_a = filtro_a / filtro_a.sum()
    # Filtro de media en forma de cruz (disco 3x3)
    filtro_b = np.array([[0.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.0]])
    filtro_b = filtro_b / filtro_b.sum()
    # Filtro de extracción de borde horizontal (derivada vertical)
    filtro_c = np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -1.0, -1.0]])

    visualizar_imagenes(
        [filtro_a, filtro_b, filtro_c],
        ("filtro A", "filtro B", "filtro C"),
        3,
        1,
        rescale_colors=False,
    )

    image_fa = scipy.ndimage.correlate(img_gray, filtro_a)
    image_fb = scipy.ndimage.correlate(img_gray, filtro_b)
    image_fc = scipy.ndimage.correlate(img_gray, filtro_c)

    visualizar_imagenes(
        [img_gray, image_fa, image_fb, image_fc],
        ("Original", "filtro A", "filtro B", "filtro C"),
        4,
        1,
        rescale_colors=False,
        save_figure=True,
        figure_save_path=output_folder / "fig_efectos_filtros_lineales.png",
    )


def do_test_restauracion_imagen():
    """Restauración de una imagen con ruido.

    skimage dispone de funciones de filtrado que permiten aplicar directamente los filtros:
    https://scikit-image.org/docs/stable/api/skimage.filters.html

    Ejercicio P04.02
    TODO:
        Aplica a la imagen de la mariposa con ruido (file_mariposa_noisy) filtros gaussianos
        y de mediana; visualiza el resultado y elige los filtros que mejor la restauran.
        Prueba distintos tamaños de filtro y analiza los resultados.
        También puedes añadir ruido tú mismo con add_noise_to_image() a file_mariposa.
        ¿Qué filtros funcionan mejor? ¿Cuál es la causa?
        Guarda las figuras en outs/exercise_04/fig_restauracion_imagen_XXX.png

    Respuesta:
        (Escribe aquí tu respuesta.)
    """


def do_test_afilado_imagen():
    """Realce (afilado) de una imagen.

    Combinando filtros gaussianos se pueden extraer las altas frecuencias de la imagen
    (bordes) y añadirlas a la imagen original: I_afilada = I + k * (I - G_sigma * I).

    Ejercicio P04.03
    TODO:
        Selecciona una imagen un poco borrosa.
        Realiza las combinaciones de filtros necesarias para afilarla y explica el proceso.
        Guarda las figuras en outs/exercise_04/fig_afilado_imagen_XXX.png

    Respuesta:
        (Escribe aquí tu respuesta.)
    """


def do_test_gradiente_imagen():
    """Gradiente de la imagen con el filtro de Sobel.

    Ejercicio P04.04
    TODO:
        Para la imagen sudoku:
        - Calcula y visualiza el gradiente horizontal y vertical con el filtro de Sobel
          (usa scipy.ndimage.convolve() con SOBEL_H y SOBEL_V).
        - Calcula y visualiza el módulo y el argumento del gradiente.
        Guarda las figuras en outs/exercise_04/fig_gradiente_imagen_XXX.png

    Respuesta:
        (Escribe aquí tu respuesta.)
    """
    img_in = cargar_imagen(file_sudoku, as_gray=True)
    visualizar_imagen(img_in, "Imagen Original")

    print("Núcleo de Sobel horizontal (bordes horizontales, Gy):\n", SOBEL_H)
    print("Núcleo de Sobel vertical (bordes verticales, Gx):\n", SOBEL_V)


def do_test_canny():
    """Detector de bordes de Canny.

    Ejercicio P04.05
    TODO:
        Para la imagen sudoku aplica skimage.feature.canny.
        Analiza el efecto de sus parámetros (sigma, low_threshold, high_threshold).
        Guarda la imagen que mejor aísle los bordes en outs/exercise_04/fig_canny_XXX.png

    Respuesta:
        (Escribe aquí tu respuesta.)
    """
    img_in = cargar_imagen(file_sudoku, as_gray=True)
    visualizar_imagen(img_in, "Imagen Original")


def do_test_frangi():
    """Filtro de Frangi (realce de estructuras tubulares).

    Ejercicio P04.06
    TODO:
        Elige una imagen (FICHERO_FRANGI) y aplica skimage.filters.frangi.
        Analiza el efecto de sus parámetros (sigmas, black_ridges).
        Guarda la imagen que mejor aísle las estructuras en outs/exercise_04/fig_frangi_XXX.png

    Respuesta:
        (Escribe aquí tu respuesta.)
    """
    img_in = cargar_imagen(data_path(*FICHERO_FRANGI.split("/")), as_gray=True)
    visualizar_imagen(img_in, "Imagen Original")


TESTS = {
    f.__name__: f
    for f in (
        do_test_efectos_filtros_lineales,
        do_test_restauracion_imagen,
        do_test_afilado_imagen,
        do_test_gradiente_imagen,
        do_test_canny,
        do_test_frangi,
    )
}

if __name__ == "__main__":
    ejecutar(TESTS, por_defecto=["do_test_efectos_filtros_lineales"])
    esperar_usuario()
