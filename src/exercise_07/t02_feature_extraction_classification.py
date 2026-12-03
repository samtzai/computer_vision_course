"""Práctica 7 (opcional) · Segmentación de una clase por color y textura (t02_feature_extraction_classification.py).

Grupo: ________    Integrantes: ________________________________

Práctica de ampliación: se hace si el calendario lo permite.
A partir de las funciones de ``t01_feature_extraction_classification.py`` se construye un
algoritmo que segmente UNA clase de la imagen de Donostia: bosque, edificios, playa o agua.

Cómo ejecutarlo:
    uv run python -m src.exercise_07.t02_feature_extraction_classification

Responde a cada pregunta en su bloque ``Respuesta:``.
Las figuras se guardan en ``outs/exercise_07/``.
"""

import numpy as np

from src.exercise_07.t01_feature_extraction_classification import (
    STEP,
    extract_image_descriptor_mean_var,
    generate_supervised_model,
    segment_supervised,
)
from src.utils import cargar_imagen, data_path, output_dir, visualizar_imagenes
from src.utils.cli import ejecutar, esperar_usuario

file_donosti = data_path("color", "donosti.jpg")

output_folder = output_dir(__file__)

# TODO: define rectángulos (fila_ini, fila_fin, col_ini, col_fin) en píxeles de la imagen
# original con ejemplos de la clase elegida (CLASE_OBJETIVO) y de "resto".
CLASE_OBJETIVO = "agua"
ROIS_CLASE = [(0, 0, 0, 0)]
ROIS_RESTO = [(0, 0, 0, 0)]


def puntos_de_rois(rois, step=STEP):
    """Convierte rectángulos de la imagen original en puntos (fila, col) de la rejilla."""
    puntos = []
    for f0, f1, c0, c1 in rois:
        for f in range(f0 // step, max(f0 // step + 1, f1 // step)):
            for c in range(c0 // step, max(c0 // step + 1, c1 // step)):
                puntos.append((f, c))
    return puntos


def do_test_segmentar_clase():
    """Segmentación binaria de una clase (bosque, edificios, playa o agua).

    Ejercicio P07.04
    TODO:
        - Elige la clase a segmentar (CLASE_OBJETIVO) y define ROIS_CLASE y ROIS_RESTO con
          ejemplos de esa clase y del resto de la imagen.
        - Por simplicidad céntrate en los descriptores de color (media y desviación de Lab);
          como mejora, añade los de textura (LBP) y compara.
        - Entrena el modelo, segmenta la imagen y guarda la máscara resultante en
          outs/exercise_07/fig_segmentacion_<clase>.png
        - Explica el código y analiza los errores (falsos positivos y negativos).

    Respuesta:
        (Escribe aquí tu respuesta.)
    """
    from skimage.color import rgb2lab

    image_rgb = cargar_imagen(file_donosti)
    descriptor = extract_image_descriptor_mean_var(rgb2lab(image_rgb))

    puntos_clase = puntos_de_rois(ROIS_CLASE)
    puntos_resto = puntos_de_rois(ROIS_RESTO)
    if ROIS_CLASE == [(0, 0, 0, 0)] or ROIS_RESTO == [(0, 0, 0, 0)]:
        print("Define primero ROIS_CLASE y ROIS_RESTO (ver TODO).")
        return None

    y = [1] * len(puntos_clase) + [0] * len(puntos_resto)
    model, scaler = generate_supervised_model(descriptor, puntos_clase + puntos_resto, y)
    probability, segmentation = segment_supervised(descriptor, model, scaler)
    mascara = segmentation.astype(bool)
    visualizar_imagenes(
        [
            image_rgb[: segmentation.shape[0] * STEP : STEP, : segmentation.shape[1] * STEP : STEP],
            mascara,
            probability[:, :, 1],
        ],
        ["original", f"máscara {CLASE_OBJETIVO}", "probabilidad"],
        3,
        1,
        save_figure=True,
        figure_save_path=output_folder / f"fig_segmentacion_{CLASE_OBJETIVO}.png",
    )
    print(f"Fracción de la imagen segmentada como {CLASE_OBJETIVO}: {np.mean(mascara):.2%}")
    return mascara


TESTS = {"do_test_segmentar_clase": do_test_segmentar_clase}

if __name__ == "__main__":
    ejecutar(TESTS)
    esperar_usuario()
