"""Práctica 3 · Operaciones de histograma (t01_operaciones_histograma.py).

Grupo: ________    Integrantes: ________________________________

Histograma, estirado (stretching), ecualización y ecualización adaptativa (CLAHE).
La teoría está en ``src/exercise_03/readme_exercise.md``.

Cómo ejecutarlo:
    uv run python -m src.exercise_03.t01_operaciones_histograma --list
    uv run python -m src.exercise_03.t01_operaciones_histograma --test do_test02

Responde a cada pregunta en su bloque ``Respuesta:``.
Las figuras se guardan en ``outs/exercise_03/``.
"""

import matplotlib.pyplot as plt
import numpy as np
import skimage.exposure

from src.utils import cargar_imagen, data_path, output_dir, visualizar_imagen
from src.utils.cli import ejecutar, esperar_usuario
from src.utils.viz import mostrar

file_histo = data_path("histograma", "cerebro_1.jpg")
file_sudoku = data_path("morfologicos", "sudoku.jpg")

output_folder = output_dir(__file__)


def estirar_histograma(img_in: np.ndarray, min_out: float = 0, max_out: float = 255) -> np.ndarray:
    r"""Estirado lineal del histograma.

    .. math:: I_o = (I_i - \min_i)\,\frac{\max_o - \min_o}{\max_i - \min_i} + \min_o
    """
    img_in = img_in.astype(float)
    min_in = img_in.min()
    max_in = img_in.max()
    return (img_in - min_in) * ((max_out - min_out) / (max_in - min_in)) + min_out


def do_test01():
    """Cálculo y visualización de un histograma.

    Ejercicio P03.01
    TODO:
        Comenta qué se observa en la distribución del histograma.

    Respuesta:
        (Escribe aquí tu respuesta.)
    """
    img_in = cargar_imagen(file_histo, as_gray=True)  # float en [0, 1]
    visualizar_imagen(img_in, "Cerebro")

    # Con numpy
    hist, _ = np.histogram(img_in.ravel(), 256, (0, 1.0))
    plt.figure()
    plt.plot(hist)
    plt.title("Histograma (numpy)")
    plt.savefig(output_folder / "fig_test01_histograma.png", dpi=150)
    mostrar()

    # Con matplotlib
    plt.figure()
    plt.hist(img_in.ravel() * 255, 256, (0, 256), color="r")
    plt.xlim((0, 256))
    plt.title("Histograma (matplotlib)")
    mostrar()


def do_test02():
    """Estirado, ecualización y ecualización adaptativa (CLAHE) del histograma.

    Ejercicio P03.02
    TODO:
        Comenta qué se observa en la distribución del histograma en cada uno de los pasos.

    Respuesta:
        (Escribe aquí tu respuesta.)
    """
    img_in = cargar_imagen(file_histo)
    if img_in.ndim == 3:
        img_in = np.average(img_in, axis=-1)  # convertir a gris (0-255)

    # Stretching manual y con skimage
    img_stretched = estirar_histograma(img_in, 0, 255)
    img_stretched2 = skimage.exposure.rescale_intensity(img_in, out_range=(0, 255))
    print("Diferencia máxima entre ambos estirados:", np.abs(img_stretched - img_stretched2).max())

    # Ecualización de histograma
    img_equ = (skimage.exposure.equalize_hist(img_in) * 255).astype("uint8")

    # Ecualización de histograma adaptativa (CLAHE)
    img_adapt_equ = skimage.exposure.equalize_adapthist(
        img_in.astype(float) / 255, kernel_size=None, clip_limit=0.01, nbins=256
    )

    fig = plt.figure(figsize=(10, 3))
    for i, (img, titulo, color) in enumerate(
        (
            (img_in, "original", "b"),
            (img_stretched2, "estirado", "r"),
            (img_equ, "ecualizado", "g"),
            (img_adapt_equ * 255, "CLAHE", "k"),
        )
    ):
        plt.subplot(1, 4, i + 1)
        plt.hist(img.ravel(), 256, (0, 256), color=color)
        plt.title(titulo)
    fig.savefig(output_folder / "fig_test02_histogramas.png", dpi=150)
    mostrar()

    fig = plt.figure(figsize=(10, 3))
    for i, (img, titulo, vmax) in enumerate(
        (
            (img_in, "original", 255),
            (img_stretched2, "estirado", 255),
            (img_equ, "ecualizado", 255),
            (img_adapt_equ, "CLAHE", 1),
        )
    ):
        plt.subplot(1, 4, i + 1)
        plt.imshow(img, cmap="gray", vmin=0, vmax=vmax)
        plt.title(titulo)
        plt.axis("off")
    fig.savefig(output_folder / "fig_test02_imagenes.png", dpi=150)
    mostrar()


def do_test03():
    """Histograma de la imagen sudoku.

    Ejercicio P03.03
    TODO:
        Repite do_test02 con la imagen sudoku.jpg (file_sudoku):
        - Extrae y visualiza los histogramas de la imagen original, estirada y ecualizada.
        - Analiza el uso de CLAHE (equalize_adapthist) en esta imagen.
        - Guarda las figuras en outs/exercise_03/fig_test03_XXX.png

    Respuesta:
        (Comenta los resultados.)
    """


def do_test04():
    """Histograma de una imagen médica de tu elección.

    Ejercicio P03.04
    TODO:
        Completa do_test02 con una imagen médica de tu elección (cópiala en data/):
        - Extrae y visualiza los histogramas de la imagen original, estirada y ecualizada.
        - Analiza el uso de CLAHE en esta imagen.
        - Guarda las figuras en outs/exercise_03/fig_test04_XXX.png

    Respuesta:
        (Comenta los resultados.)
    """


TESTS = {f.__name__: f for f in (do_test01, do_test02, do_test03, do_test04)}

if __name__ == "__main__":
    ejecutar(TESTS, por_defecto=["do_test01", "do_test02"])
    esperar_usuario()
