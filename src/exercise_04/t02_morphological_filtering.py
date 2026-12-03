"""Práctica 4 · Filtrado morfológico (t02_filtrado_morfologico.py).

Grupo: ________    Integrantes: ________________________________

Erosión, dilatación, apertura y cierre en imágenes binarias y en niveles de gris.

Cómo ejecutarlo:
    uv run python -m src.exercise_04.t02_filtrado_morfologico --list
    uv run python -m src.exercise_04.t02_filtrado_morfologico --test do_test_gray_morphology

Responde a cada pregunta en su bloque ``Respuesta:``.
Las figuras se guardan en ``outs/exercise_04/``.
"""

import skimage.color
import skimage.filters
from skimage.morphology import closing, disk, footprint_rectangle  # noqa: F401  (para el alumno)

from src.utils import cargar_imagen, data_path, output_dir, visualizar_imagenes
from src.utils.cli import ejecutar, esperar_usuario

file_sudoku = data_path("morfologicos", "sudoku.jpg")
file_windows = data_path("morfologicos", "windows.jpg")

output_folder = output_dir(__file__)


def sudoku_binario():
    """Devuelve la imagen sudoku en gris y su binarización adaptativa (dígitos = True)."""
    image_gray = cargar_imagen(file_sudoku, as_gray=True)
    img_threshold = skimage.filters.threshold_local(image_gray, 65, offset=0)
    return image_gray, image_gray < img_threshold


def do_test_binary_morphology_filter_1():
    """Erosión, dilatación, apertura y cierre sobre una imagen binaria.

    Ejercicio P04.07
    TODO:
        Sobre la imagen binaria aplica, con tres tamaños de elemento estructural (incluyendo
        elementos rectangulares, footprint_rectangle((alto, ancho)), y discos, disk(r)):
        - un filtro de erosión,
        - un filtro de dilatación,
        - un filtro de apertura,
        - un filtro de cierre.
        Guarda las imágenes en outs/exercise_04/binary_morphology_filter_1_XXX.png

    Respuesta:
        (Describe el efecto de cada operación y del tamaño/forma del elemento estructural.)
    """
    image_gray, image_binary_adaptive = sudoku_binario()
    visualizar_imagenes([image_gray, image_binary_adaptive], ["orig", "binary"], 2, 1)


def do_test_gray_morphology():
    """Morfología en gris: estimación y corrección de la iluminación no homogénea.

    Ejercicio P04.08
    TODO:
        Las operaciones morfológicas permiten aislar el fondo (la iluminación no homogénea).
        Un cierre con un elemento estructural grande elimina los dígitos oscuros y deja sólo
        el fondo; dividiendo (o restando) la imagen por ese fondo se corrige la iluminación.
        Revisa el código y prueba distintos elementos estructurales (tamaños y formas, p. ej.
        footprint_rectangle((1, 9)) y footprint_rectangle((9, 1))).
        Guarda las figuras en outs/exercise_04/gray_morphology_XXX.png

    Respuesta:
        (Escribe aquí tu respuesta.)
    """
    image_gray = cargar_imagen(file_sudoku, as_gray=True)
    imagen_fondo = closing(image_gray, footprint_rectangle((9, 9)))
    imagen_corregida = image_gray / (imagen_fondo + 0.001)

    visualizar_imagenes(
        [image_gray, imagen_fondo, imagen_corregida],
        ["orig", "fondo (cierre 9x9)", "corregida"],
        3,
        1,
        save_figure=True,
        figure_save_path=output_folder / "gray_morphology_cierre_9x9.png",
    )


def do_test_binary_morphology_filter_2():
    """Cadena de filtros morfológicos para aislar dígitos y retícula del sudoku.

    Ejercicio P04.09
    TODO:
        Sobre la imagen binaria, diseña la cadena de filtros más adecuada para quedarte sólo
        con los números del sudoku y la retícula. Recuerda que puedes combinar resultados de
        distintos filtros con operaciones lógicas.
        - Explica el proceso.
        - ¿Ayuda aplicar filtros morfológicos en niveles de gris antes del umbralizado?
        Guarda las imágenes en outs/exercise_04/binary_morphology_filter_2_XXX.png

    Respuesta:
        (Escribe aquí tu respuesta.)
    """
    image_gray, image_binary_adaptive = sudoku_binario()
    visualizar_imagenes([image_gray, image_binary_adaptive], ["orig", "binary"], 2, 1)


TESTS = {
    f.__name__: f
    for f in (
        do_test_binary_morphology_filter_1,
        do_test_gray_morphology,
        do_test_binary_morphology_filter_2,
    )
}

if __name__ == "__main__":
    ejecutar(TESTS, por_defecto=["do_test_gray_morphology"])
    esperar_usuario()
