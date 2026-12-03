"""Práctica 2 · Trabajo de Barrio Sésamo (t02_plantilla.py).

Grupo: ________    Integrantes: ________________________________

Cómo ejecutarlo:
    uv run python -m src.exercise_02.t02_plantilla

Responde a cada pregunta en su bloque ``Respuesta:``.
Las figuras se guardan en ``outs/exercise_02/``.
"""

from src.utils import cargar_imagen, data_path, output_dir, visualizar_imagen
from src.utils.cli import ejecutar

file_img_01 = data_path("color", "barrio_sesamo.jpg")
file_img_02 = data_path("color", "espinete.jpg")

output_folder = output_dir(__file__)


def integrar_a_espinete():
    """Canales de color, slicing de caras e integración de Espinete en la foto de grupo.

    Ejercicio P02.10
    TODO:
        Sobre la imagen de grupo, extrae los tres canales de color y píntalos por separado.
        Analiza la relación entre la imagen de gris de cada canal R, G y B y su color.
        Guarda los tres canales (fig_espinete_r.png, fig_espinete_g.png, fig_espinete_b.png).

    Respuesta:
        (Escribe aquí tu respuesta.)

    Ejercicio P02.11
    TODO:
        Pon a cero todos los canales menos uno y pinta la imagen resultante.
        Repite con las tres combinaciones posibles (fig_espinete_r2.png, ...).

    Respuesta:
        (Escribe aquí tu respuesta.)

    Ejercicio P02.12
    TODO:
        Mediante slicing, extrae las caras de Coco, Epi, Blas y Triki y visualiza cada cara
        en un subplot (usa visualizar_imagenes). Guarda la figura (fig_caras.png).

    Respuesta:
        (Indica las coordenadas que has usado y cómo las has obtenido.)

    Ejercicio P02.13
    TODO:
        Espinete no está en la foto de grupo: inclúyelo mediante slicing y guarda la figura
        (fig_espinete_grupo.png).
        Bonus: pégalo sin su fondo blanco usando una máscara (como en do_test09):
          1. Calcula la imagen binaria con los píxeles de Espinete que no son blancos.
          2. Multiplica esta máscara por la imagen de Espinete.
          3. Suma el resultado a la imagen de grupo (con slicing), tras anular esa zona.
        También puede hacerse con bucles for píxel a píxel (más lento).

    Respuesta:
        (Explica el algoritmo desarrollado.)
    """
    img_grupo = cargar_imagen(file_img_01)
    img_espinete = cargar_imagen(file_img_02)

    visualizar_imagen(img_grupo, titulo="imagen grupo")
    visualizar_imagen(img_espinete, titulo="imagen espinete")

    # P02.10 TODO
    # visualizar_imagen(canal_R, titulo="???", save_figure=True,
    #                   figure_save_path=output_folder / "fig_espinete_r.png")

    # P02.11 TODO
    # P02.12 TODO
    # P02.13 TODO


TESTS = {"integrar_a_espinete": integrar_a_espinete}

if __name__ == "__main__":
    ejecutar(TESTS)
