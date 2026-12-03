"""Práctica 2 · Operaciones básicas con imágenes (t01_operaciones_basicas.py).

Grupo: ________    Integrantes: ________________________________

Tipos de dato, canales de color, slicing / ROIs, aritmética de imágenes y máscaras.
La teoría está en ``src/exercise_02/readme_exercise.md``.

Cómo ejecutarlo:
    uv run python -m src.exercise_02.t01_operaciones_basicas --list
    uv run python -m src.exercise_02.t01_operaciones_basicas --test do_test04
    uv run python -m src.exercise_02.t01_operaciones_basicas --test all

Responde a cada pregunta en el bloque ``Respuesta:`` de su función.
Las figuras se guardan en ``outs/exercise_02/``.
"""

import numpy as np
import skimage.color

from src.utils import cargar_imagen, data_path, output_dir, visualizar_imagen
from src.utils.cli import ejecutar, esperar_usuario

# TODO: elige una imagen a color para los ejercicios 03, 04 y 05 (p. ej. "color/flor.jpg")
FICHERO_ELEGIDO_ESTUDIANTE = "color/paisaje_01.jpg"

file_img_01 = data_path("underwater", "Ancuti01.png")
file_img_02 = data_path("underwater", "Ancuti03.png")
file_logo = data_path("mascaras", "logo_ehu.png")
file_base = data_path("mascaras", "orto.jpg")

output_folder = output_dir(__file__)


def imagen_elegida() -> np.ndarray:
    return cargar_imagen(data_path(*FICHERO_ELEGIDO_ESTUDIANTE.split("/")))


def do_test01():
    """Dimensiones, tamaño y tipo de dato de una imagen.

    Ejercicio P02.01
    TODO:
        Comenta lo que hace el código. ¿Qué significan shape, size y dtype?

    Respuesta:
        (Escribe aquí tu respuesta.)
    """
    img_in = cargar_imagen(file_img_01)
    print("Dimensiones: " + str(img_in.shape))
    print("Tamaño (número píxeles x canales): " + str(img_in.size))
    print("Tipo de dato: " + str(img_in.dtype))

    # copiar imagen
    img_out = img_in.copy()
    print("Dimensiones: " + str(img_out.shape))
    print("Tamaño (número píxeles x canales): " + str(img_out.size))
    print("Tipo de dato: " + str(img_out.dtype))


def do_test02():
    """Bucle de carga y visualización de imágenes.

    Ejercicio P02.02
    TODO:
        Comenta lo que hace el código.

    Respuesta:
        (Escribe aquí tu respuesta.)
    """
    for i in range(1, 11):
        file_img = data_path("underwater", f"Ancuti{i:02d}.png")
        print("Imagen: " + str(file_img))
        img_in = cargar_imagen(file_img)
        visualizar_imagen(img_in, f"imagen número {i}", block=True)


def do_test03():
    """Conversión de color a gris.

    Ejercicio P02.03
    TODO:
        Sobre la imagen a color elegida por ti (FICHERO_ELEGIDO_ESTUDIANTE):
        - ¿Cuál es el tamaño de img_in y de img_out? ¿Y su tipo de dato?
        - Modifica la función para que en el título aparezca el tamaño de la imagen
          (alto, ancho, número de canales) y guarda las figuras en outs/exercise_02/.

    Respuesta:
        (Escribe aquí tu respuesta.)
    """
    img_in = cargar_imagen(file_img_01)
    img_out = skimage.color.rgb2gray(img_in)

    visualizar_imagen(
        img_in,
        titulo="imagen original",
        save_figure=True,
        figure_save_path=output_folder / "fig_test03_in.png",
    )
    visualizar_imagen(
        img_out,
        titulo="imagen gris",
        save_figure=True,
        figure_save_path=output_folder / "fig_test03_out.png",
    )


def do_test04():
    """Separación de canales R, G y B.

    Ejercicio P02.04
    TODO:
        Sobre la imagen a color elegida por ti:
        - Elige uno de los tres canales de img_in y ponlo a cero usando slicing
          (el slicing también sirve para asignar).
        - Visualiza y comenta el resultado. Guarda la figura resultante.

    Respuesta:
        (Escribe aquí tu respuesta.)
    """
    img_in = cargar_imagen(file_img_01)

    visualizar_imagen(
        img_in,
        titulo="imagen original",
        save_figure=True,
        figure_save_path=output_folder / "fig_test04_in.png",
    )

    # skimage carga las imágenes en orden R, G, B
    canal_r = img_in[:, :, 0]
    canal_g = img_in[:, :, 1]
    canal_b = img_in[:, :, 2]

    for canal, nombre in ((canal_r, "r"), (canal_g, "g"), (canal_b, "b")):
        visualizar_imagen(
            canal,
            titulo=f"canal {nombre}",
            save_figure=True,
            figure_save_path=output_folder / f"fig_test04_{nombre}.png",
        )

    # TODO: img_in_un_canal_a_cero = ...
    # visualizar_imagen(img_in_un_canal_a_cero, titulo="imagen con un canal eliminado",
    #                   save_figure=True,
    #                   figure_save_path=output_folder / "fig_test04_canal_eliminado.png")


def do_test05():
    """Regiones de interés (ROI) mediante slicing.

    Ejercicio P02.05
    TODO:
        Repite el código sobre la imagen a color elegida por ti y guarda la figura.
        ¿Qué hace el código? ¿Qué representan los índices [15:350, 180:480, :]?

    Respuesta:
        (Escribe aquí tu respuesta.)
    """
    img_in = cargar_imagen(file_img_01)
    img_roi = img_in[15:350, 180:480, :]
    visualizar_imagen(
        img_roi,
        titulo="imagen ROI",
        save_figure=True,
        figure_save_path=output_folder / "fig_test05_roi.png",
    )


def do_test06():
    """Sustituir una ROI por su versión en gris.

    Ejercicio P02.06
    TODO:
        ¿Qué hace el código?

    Respuesta:
        (Escribe aquí tu respuesta.)
    """
    img_in = cargar_imagen(file_img_01)
    visualizar_imagen(img_in, titulo="imagen original")
    img_roi = img_in[15:350, 180:480, :]
    img_roi_gris = np.average(img_roi, axis=2)  # gris como la media de R, G y B

    img_out = img_in.copy()
    img_out[15:350, 180:480, 0] = img_roi_gris
    img_out[15:350, 180:480, 1] = img_roi_gris
    img_out[15:350, 180:480, 2] = img_roi_gris

    visualizar_imagen(
        img_out,
        titulo="imagen reconstruida",
        save_figure=True,
        figure_save_path=output_folder / "fig_test06_recon.png",
    )


def do_test07():
    """Copiar una región de una imagen en otra posición.

    Ejercicio P02.07
    TODO:
        Basándote en el ejemplo anterior, cambia la estatua por el buzo.
        Guarda la figura en outs/exercise_02/fig_test07_recon.png.

    Respuesta:
        (Explica cómo has localizado las coordenadas y cómo has hecho la copia.)
    """
    img_in = cargar_imagen(file_img_01)
    visualizar_imagen(img_in, titulo="imagen original")

    # TODO: tu código aquí
    # visualizar_imagen(img_out, titulo="imagen reconstruida", save_figure=True,
    #                   figure_save_path=output_folder / "fig_test07_recon.png")


def do_test08():
    """Aritmética de imágenes: suma, resta, valor absoluto y blending.

    Ejercicio P02.08
    TODO:
        Revisa el código y analiza los resultados:
        - ¿Cuál es el tipo de dato de la imagen?
        - ¿Cuál es el valor máximo que puede alcanzar img_suma? ¿Qué ocurre al saturar?
        - ¿Qué pasa si conviertes las imágenes a números reales (líneas comentadas) y repites?

    Respuesta:
        (Escribe aquí tu respuesta.)
    """
    img_in1 = cargar_imagen(file_img_01)
    img_in2 = cargar_imagen(file_img_02)

    # img_in1 = cargar_imagen(file_img_01).astype(float) / 255.0
    # img_in2 = cargar_imagen(file_img_02).astype(float) / 255.0

    visualizar_imagen(img_in1, titulo="imagen 1")
    visualizar_imagen(img_in2, titulo="imagen 2")

    img_suma = img_in1 + img_in2
    visualizar_imagen(
        img_suma,
        titulo="imagen suma",
        save_figure=True,
        figure_save_path=output_folder / "fig_test08_suma.png",
    )

    img_resta = img_in1 - img_in2
    visualizar_imagen(
        img_resta,
        titulo="imagen resta",
        save_figure=True,
        figure_save_path=output_folder / "fig_test08_resta.png",
    )

    img_resta_abs = np.abs(img_in1 - img_in2)
    visualizar_imagen(
        img_resta_abs,
        titulo="imagen resta abs",
        save_figure=True,
        figure_save_path=output_folder / "fig_test08_resta_abs.png",
    )

    img_blending = 0.30 * img_in1 + 0.70 * img_in2
    visualizar_imagen(
        img_blending / 255.0,
        titulo="imagen blending",
        save_figure=True,
        figure_save_path=output_folder / "fig_test08_blending.png",
    )


def do_test09():
    """Operaciones lógicas y máscaras: pegar el logo de la UPV/EHU sobre una ortofoto.

    Ejercicio P02.09
    TODO:
        Revisa el código y analiza los resultados. Presta atención a la máscara:
        la necesitarás para el trabajo de Barrio Sésamo (t02_plantilla.py).
        ¿Cómo afecta el valor de threshold?
        Guarda la figura final en outs/exercise_02/fig_test09_mascara.png.

    Respuesta:
        (Escribe aquí tu respuesta.)
    """
    img_logo = cargar_imagen(file_logo)
    img_base = cargar_imagen(file_base)
    visualizar_imagen(img_base, titulo="imagen base")
    visualizar_imagen(img_logo, titulo="imagen logo")

    # Seleccionar la zona de la imagen donde irá el logo
    rows, cols, _ = img_logo.shape
    roi = img_base[0:rows, 0:cols, :]

    # Ojo: rgb2gray convierte la imagen a float y la reescala de cero a uno
    img_logo_gris = skimage.color.rgb2gray(img_logo)

    # Máscara de la información del logo
    threshold = 0.2
    mask = img_logo_gris > threshold
    visualizar_imagen(mask, titulo="máscara logo")

    mask_inv = np.logical_not(mask)
    visualizar_imagen(mask_inv, titulo="máscara invertida")

    # Máscaras con tres canales para poder multiplicar con imágenes RGB
    mask_inv = np.stack((mask_inv, mask_inv, mask_inv), axis=-1)
    mask = np.stack((mask, mask, mask), axis=-1)

    # Poner a 0 la zona del logo que no nos interesa
    img_logo_limpia = mask * img_logo
    visualizar_imagen(img_logo_limpia, titulo="logo limpio")

    # Poner a 0 la zona de la imagen base donde irá el logo
    img_roi_limpia = mask_inv * roi
    visualizar_imagen(img_roi_limpia, titulo="ROI de la base limpia")

    dst = img_roi_limpia + img_logo_limpia
    visualizar_imagen(dst, titulo="suma")

    img_base[0:rows, 0:cols] = dst
    visualizar_imagen(
        img_base,
        titulo="logo sobre la ortofoto",
        save_figure=True,
        figure_save_path=output_folder / "fig_test09_mascara.png",
    )


TESTS = {
    f.__name__: f
    for f in (
        do_test01,
        do_test02,
        do_test03,
        do_test04,
        do_test05,
        do_test06,
        do_test07,
        do_test08,
        do_test09,
    )
}

if __name__ == "__main__":
    ejecutar(TESTS, por_defecto=["do_test01"])
    esperar_usuario()
