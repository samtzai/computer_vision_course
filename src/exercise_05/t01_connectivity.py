"""Práctica 5 · Conectividad y etiquetado de imágenes binarias (t01_connectivity.py).

Grupo: ________    Integrantes: ________________________________

Etiquetado de componentes conexas (``label``), medida de propiedades (``regionprops``)
y control de calidad de granos de arroz y garbanzos.

Cómo ejecutarlo:
    uv run python -m src.exercise_05.t01_connectivity --list
    uv run python -m src.exercise_05.t01_connectivity --test do_test_image_connectivity_coins

Responde a cada pregunta en su bloque ``Respuesta:``.
Las figuras se guardan en ``outs/exercise_05/``.
"""

import math

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from skimage import data
from skimage.color import label2rgb
from skimage.draw import ellipse
from skimage.filters import threshold_otsu
from skimage.measure import label, regionprops
from skimage.morphology import closing, dilation, disk, erosion, footprint_rectangle, opening
from skimage.segmentation import clear_border
from skimage.transform import rotate

from src.utils import cargar_imagen, data_path, output_dir, visualizar_imagen
from src.utils.cli import ejecutar, esperar_usuario
from src.utils.viz import mostrar

file_rice = data_path("conectividad", "rice.png")
file_garbanzos = data_path("conectividad", "garbanzos.bmp")

output_folder = output_dir(__file__)


def do_test_image_connectivity_coins():
    """Etiquetado de monedas con label y regionprops.

    Ejercicio P05.01
    TODO:
        Observa el código y el uso de las funciones label y regionprops; las usarás en los
        ejercicios siguientes. ¿Qué hace clear_border? ¿Por qué se filtra por área?

    Respuesta:
        (Escribe aquí tu respuesta.)
    """
    image = data.coins()[50:-50, 50:-50]
    thresh = threshold_otsu(image)
    bw = closing(image > thresh, footprint_rectangle((3, 3)))

    # eliminar los objetos que tocan el borde de la imagen
    cleared = clear_border(bw)

    label_image = label(cleared)
    image_label_overlay = label2rgb(label_image, image=image)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.imshow(image_label_overlay)

    for region in regionprops(label_image):
        # nos quedamos con las regiones suficientemente grandes
        if region.area >= 100:
            minr, minc, maxr, maxc = region.bbox
            rect = mpatches.Rectangle(
                (minc, minr), maxc - minc, maxr - minr, fill=False, edgecolor="red", linewidth=2
            )
            ax.add_patch(rect)

    ax.set_axis_off()
    plt.tight_layout()
    fig.savefig(output_folder / "fig_connectivity_coins.png", dpi=150)
    mostrar()


def do_test_image_connectivity_ellipse():
    """Centroide, orientación, ejes y caja de una elipse.

    Ejercicio P05.02
    TODO:
        Observa el uso de centroid, orientation, major_axis_length, minor_axis_length y bbox.
        Lo utilizarás en los ejercicios siguientes.

    Respuesta:
        (Escribe aquí tu respuesta.)
    """
    image = np.zeros((600, 600))
    rr, cc = ellipse(300, 350, 100, 220)
    image[rr, cc] = 1
    image = rotate(image, angle=15, order=0)

    label_img = label(image)
    regions = regionprops(label_img)

    fig, ax = plt.subplots()
    ax.imshow(image, cmap="gray")

    for props in regions:
        y0, x0 = props.centroid
        orientation = props.orientation
        x1 = x0 + math.cos(orientation) * 0.5 * props.axis_minor_length
        y1 = y0 - math.sin(orientation) * 0.5 * props.axis_minor_length
        x2 = x0 - math.sin(orientation) * 0.5 * props.axis_major_length
        y2 = y0 - math.cos(orientation) * 0.5 * props.axis_major_length

        ax.plot((x0, x1), (y0, y1), "-r", linewidth=2.5)
        ax.plot((x0, x2), (y0, y2), "-r", linewidth=2.5)
        ax.plot(x0, y0, ".g", markersize=15)

        minr, minc, maxr, maxc = props.bbox
        bx = (minc, maxc, maxc, minc, minc)
        by = (minr, minr, maxr, maxr, minr)
        ax.plot(bx, by, "-b", linewidth=2.5)

    ax.axis((0, 600, 600, 0))
    fig.savefig(output_folder / "fig_connectivity_ellipse.png", dpi=150)
    mostrar()


def do_test_image_granos_arroz():
    """Control de calidad de granos de arroz.

    Ejercicio P05.03
    TODO:
        Sobre la imagen rice.png:
        - Segmenta la imagen para aislar todos los granos de arroz (ojo: la iluminación no
          es homogénea; recuerda la corrección morfológica de la práctica 4).
        - Con las técnicas de etiquetado estudiadas calcula el área y la longitud mayor
          (eje mayor de la elipse equivalente) de cada grano.
        - Pinta la caja (bounding box) de cada objeto analizado.
        - Imagina un control de calidad para una envasadora: devuelve la media y la
          desviación típica de la longitud y del área de los granos.
        Guarda las figuras en outs/exercise_05/image_granos_arroz_XXX.png

    Respuesta:
        (Explica el proceso y da los valores obtenidos.)
    """
    image = cargar_imagen(file_rice, as_gray=True)
    visualizar_imagen(image, "rice.png")


def do_test_image_garbanzos():
    """Medida de garbanzos eliminando los fideos (código de partida).

    Ejercicio P05.04
    TODO:
        Sobre la imagen garbanzos.bmp:
        - Segmenta la imagen para aislar los garbanzos y los fideos.
        - Con las técnicas de etiquetado estudiadas calcula el área de cada garbanzo.
        - Pinta la caja de cada garbanzo analizado.
        - Devuelve la media y la desviación típica de la longitud y del área de los garbanzos.
        Ojo: hay que eliminar los fideos en algún momento del proceso.
        El código siguiente es un punto de partida: entiéndelo, coméntalo y mejóralo.
        Guarda las figuras en outs/exercise_05/image_garbanzos_XXX.png

    Respuesta:
        (Explica el proceso y da los valores obtenidos.)
    """
    image = cargar_imagen(file_garbanzos)
    imagen_b = image[:, :, 2]
    thresh = threshold_otsu(imagen_b)
    bw = imagen_b < thresh
    visualizar_imagen(bw, "binaria")
    # Rellenar agujeros
    bw = closing(bw, disk(5))
    # Quitar los fideos (objetos alargados y finos)
    bw = opening(bw, disk(25))
    visualizar_imagen(bw, "sin fideos")
    # Separar garbanzos que se tocan
    bw = erosion(bw, disk(25))
    visualizar_imagen(bw, "garbanzos separados (erosionados)")

    label_image = label(bw)
    # Al erosionar los garbanzos son más pequeños: los recuperamos dilatando cada objeto
    # por separado, para que no se vuelvan a unir.
    for i in range(1, label_image.max() + 1):
        bw_objeto_i = label_image == i
        bw_objeto_i_hinchado = dilation(bw_objeto_i, disk(25))
        label_image[bw_objeto_i_hinchado] = i

    image_label_overlay = label2rgb(label_image, image=image)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.imshow(image_label_overlay)
    lista_areas = []
    for region in regionprops(label_image):
        if region.area >= 100:
            minr, minc, maxr, maxc = region.bbox
            rect = mpatches.Rectangle(
                (minc, minr), maxc - minc, maxr - minr, fill=False, edgecolor="red", linewidth=2
            )
            ax.add_patch(rect)
            if region.axis_major_length / region.axis_minor_length < 1.3:
                lista_areas.append(region.area)

    if lista_areas:
        print(f"Área media de los garbanzos: {np.mean(lista_areas):.1f} píxeles")
    ax.set_axis_off()
    plt.tight_layout()
    fig.savefig(output_folder / "image_garbanzos_ejemplo.png", dpi=150)
    mostrar()


TESTS = {
    f.__name__: f
    for f in (
        do_test_image_connectivity_coins,
        do_test_image_connectivity_ellipse,
        do_test_image_granos_arroz,
        do_test_image_garbanzos,
    )
}

if __name__ == "__main__":
    ejecutar(TESTS, por_defecto=["do_test_image_connectivity_coins"])
    esperar_usuario()
