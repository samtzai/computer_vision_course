"""Práctica 5 · Extracción de descriptores geométricos (t02_feature_extraction.py).

Grupo: ________    Integrantes: ________________________________

A partir de una imagen binaria etiquetada se extrae, para cada objeto, un vector de
descriptores (área, extent, solidity, excentricidad) que usaremos en la práctica 6.

Cómo ejecutarlo:
    uv run python -m src.exercise_05.t02_feature_extraction

Responde a cada pregunta en su bloque ``Respuesta:``.
Las figuras se guardan en ``outs/exercise_05/``.
"""

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pandas as pd
import skimage.color
from skimage.color import label2rgb
from skimage.measure import label, regionprops
from skimage.morphology import closing

from src.utils import cargar_imagen, data_path, output_dir, visualizar_imagen
from src.utils.cli import ejecutar, esperar_usuario
from src.utils.viz import mostrar

file_geometrias = data_path("color", "geometrias.png")

output_folder = output_dir(__file__)


def extraer_descriptores(image_rgb):
    """Segmenta las figuras y devuelve (imagen de etiquetas, DataFrame de descriptores)."""
    image_gray = skimage.color.rgb2gray(image_rgb)
    image_binary = closing(image_gray > 0.1)
    label_image = label(image_binary)
    filas = [
        [r.label, r.area, r.extent, r.solidity, r.eccentricity]
        for r in regionprops(label_image)
        if r.area >= 10
    ]
    descriptores = pd.DataFrame.from_records(
        filas, columns=["Label", "Area", "Extent", "Solidity", "Eccentricity"], index="Label"
    )
    return label_image, descriptores


def do_test_image_figuras():
    """Descriptores geométricos de las figuras.

    Ejercicio P05.05
    TODO:
        Ejecuta el script y analiza el listado de descriptores. ¿Qué mide cada uno?
        ¿Cuáles permiten distinguir estrellas de círculos y cuadrados?

    Respuesta:
        (Escribe aquí tu respuesta.)
    """
    image_rgb = cargar_imagen(file_geometrias)
    visualizar_imagen(image_rgb, "Imagen original")

    label_image, descriptores = extraer_descriptores(image_rgb)
    image_label_overlay = label2rgb(label_image, image=image_rgb)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.imshow(image_label_overlay)
    for region in regionprops(label_image):
        if region.area >= 10:
            minr, minc, maxr, maxc = region.bbox
            rect = mpatches.Rectangle(
                (minc, minr), maxc - minc, maxr - minr, fill=False, edgecolor="red", linewidth=2
            )
            ax.add_patch(rect)
    ax.set_axis_off()
    plt.tight_layout()
    fig.savefig(output_folder / "fig_feature_extraction_figuras.png", dpi=150)
    mostrar()

    # pandas es una librería para manejo de datos tabulares
    print(descriptores)
    return descriptores


def do_test_image_figuras_2():
    """Clasificación de figuras por reglas sobre los descriptores.

    Ejercicio P05.06
    TODO:
        Modifica el ejercicio anterior para que:
        - a las estrellas les pinte un recuadro rojo,
        - a los círculos y cuadrados les pinte un recuadro verde.
        Guarda las figuras en outs/exercise_05/fig_feature_extraction_XXX.png

    Respuesta:
        (Explica el método empleado y los umbrales elegidos.)
    """


TESTS = {f.__name__: f for f in (do_test_image_figuras, do_test_image_figuras_2)}

if __name__ == "__main__":
    ejecutar(TESTS, por_defecto=["do_test_image_figuras"])
    esperar_usuario()
