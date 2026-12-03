"""Práctica 7 (opcional) · Descriptores de color y textura (t01_feature_extraction_classification.py).

Grupo: ________    Integrantes: ________________________________

Práctica de ampliación: se hace si el calendario lo permite.
Una imagen M x N x 3 se convierte en una imagen de descriptores M' x N' x K, donde cada
"píxel" describe una ventana de la imagen:

1) Descriptor de color: media y desviación típica de los canales Lab en la ventana.
2) Descriptor de textura: histograma de LBP (Local Binary Patterns) uniformes.

Con esos descriptores se segmenta la imagen de forma no supervisada (K-Means) y supervisada
(Random Forest, marcando puntos de cada clase con el ratón).

Cómo ejecutarlo:
    uv run python -m src.exercise_07.t01_feature_extraction_classification --list
    uv run python -m src.exercise_07.t01_feature_extraction_classification --test do_test_descriptores

Responde a cada pregunta en su bloque ``Respuesta:``.
Las figuras se guardan en ``outs/exercise_07/``.
"""

import matplotlib.pyplot as plt
import numpy as np
import skimage.feature as ft
import skimage.transform
import skimage.util
from skimage.color import rgb2lab
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

from src.utils import cargar_imagen, data_path, output_dir
from src.utils.cli import ejecutar, esperar_usuario
from src.utils.viz import es_interactivo, mostrar

file_donosti = data_path("color", "donosti.jpg")

output_folder = output_dir(__file__)

WINDOW_SIZE = 48
STEP = 8
RADIUS_LBP = 4
N_POINTS_LBP = 8 * RADIUS_LBP
N_BINS_LBP = N_POINTS_LBP + 2  # el LBP "uniform" toma P + 2 valores distintos


def descriptor_lbp_uniforme(image_rgb, radius=RADIUS_LBP, n_points=N_POINTS_LBP):
    """Calcula el LBP uniforme de cada canal: devuelve una imagen M x N x 3."""
    # LBP compara intensidades entre vecinos: se recomienda trabajar con enteros (uint8)
    image = skimage.util.img_as_ubyte(image_rgb)
    return np.stack(
        [ft.local_binary_pattern(image[:, :, c], n_points, radius, "uniform") for c in range(3)],
        axis=-1,
    )


def extract_image_descriptor_lbp(descriptor_lbp, window_size=WINDOW_SIZE, step=STEP):
    """Histograma de LBP por ventana y canal: devuelve M' x N' x (3 * N_BINS_LBP)."""
    m2 = descriptor_lbp.shape[0] // step
    n2 = descriptor_lbp.shape[1] // step
    descriptor = np.zeros((m2, n2, N_BINS_LBP * 3))
    for i in range(m2):
        for j in range(n2):
            ventana = descriptor_lbp[
                i * step : i * step + window_size, j * step : j * step + window_size
            ]
            for c in range(3):
                hist, _ = np.histogram(ventana[:, :, c], N_BINS_LBP, (0, N_BINS_LBP), density=True)
                descriptor[i, j, c * N_BINS_LBP : (c + 1) * N_BINS_LBP] = hist
    return descriptor


def extract_image_descriptor_mean_var(image, window_size=WINDOW_SIZE, step=STEP):
    """Media y desviación típica por ventana y canal: devuelve M' x N' x 6."""
    m2 = image.shape[0] // step
    n2 = image.shape[1] // step
    descriptor = np.zeros((m2, n2, 6))
    for i in range(m2):
        for j in range(n2):
            ventana = image[i * step : i * step + window_size, j * step : j * step + window_size]
            for c in range(3):
                descriptor[i, j, 2 * c] = ventana[:, :, c].mean()
                descriptor[i, j, 2 * c + 1] = ventana[:, :, c].std()
    return descriptor


def calcular_descriptores(image_rgb, use_color=True, use_texture=True):
    """Concatena los descriptores de color (Lab) y/o textura (LBP) de la imagen."""
    partes = []
    if use_color:
        partes.append(extract_image_descriptor_mean_var(rgb2lab(image_rgb)))
    if use_texture:
        partes.append(extract_image_descriptor_lbp(descriptor_lbp_uniforme(image_rgb)))
    return np.concatenate(partes, axis=-1)


def segment_unsupervised(image_descriptor, numclasses, normalize_data=True):
    """Segmenta con K-Means; devuelve una imagen de etiquetas M' x N'."""
    x = image_descriptor.reshape(-1, image_descriptor.shape[2])
    if normalize_data:
        x = StandardScaler().fit_transform(x)
    segmented = KMeans(n_clusters=numclasses, random_state=0, n_init=10).fit_predict(x)
    return segmented.reshape(image_descriptor.shape[:2])


def generate_supervised_model(image_descriptor, selected_points, y_class, normalize_data=True):
    """Entrena un Random Forest con los descriptores de los puntos (fila, columna) indicados."""
    x = np.array([image_descriptor[int(f), int(c), :] for f, c in selected_points])
    scaler = StandardScaler().fit(x) if normalize_data else None
    if scaler is not None:
        x = scaler.transform(x)
    model = RandomForestClassifier(random_state=0).fit(x, y_class)
    return model, scaler


def segment_supervised(image_descriptor, model, scaler=None):
    """Devuelve (mapa de probabilidades M' x N' x C, segmentación M' x N')."""
    x = image_descriptor.reshape(-1, image_descriptor.shape[2])
    if scaler is not None:
        x = scaler.transform(x)
    probability = model.predict_proba(x)
    segmentation = model.predict(x)
    shape = image_descriptor.shape[:2]
    return probability.reshape(*shape, probability.shape[1]), segmentation.reshape(shape)


def do_test_descriptores():
    """Visualización de los descriptores LBP (textura) y Lab (color).

    Ejercicio P07.01
    TODO:
        Analiza el código y las figuras: ¿qué información aporta cada descriptor?
        ¿Qué efecto tienen WINDOW_SIZE y STEP?

    Respuesta:
        (Escribe aquí tu respuesta.)
    """
    image_rgb = cargar_imagen(file_donosti)
    lbp = descriptor_lbp_uniforme(image_rgb)
    fig, ax = plt.subplots(4, 1, sharex=True, sharey=True, figsize=(6, 10))
    ax[0].imshow(image_rgb)
    ax[0].set_title("Original")
    for c in range(3):
        ax[c + 1].imshow(lbp[:, :, c], cmap="jet")
        ax[c + 1].set_title(f"LBP canal {c}")
    fig.savefig(output_folder / "fig_descriptores_lbp.png", dpi=150)
    mostrar()

    color = extract_image_descriptor_mean_var(rgb2lab(image_rgb))
    fig, ax = plt.subplots(3, 2, sharex=True, sharey=True, figsize=(8, 8))
    for c, nombre in enumerate("Lab"):
        ax[c][0].imshow(color[:, :, 2 * c])
        ax[c][0].set_title(f"Media {nombre}")
        ax[c][1].imshow(color[:, :, 2 * c + 1])
        ax[c][1].set_title(f"Desv. típica {nombre}")
    fig.savefig(output_folder / "fig_descriptores_lab.png", dpi=150)
    mostrar()


def do_test_unsupervised():
    """Segmentación no supervisada (K-Means) con descriptores de color y textura.

    Ejercicio P07.02
    TODO:
        Cambia el número de clases y la combinación de descriptores (use_color, use_texture).
        ¿Qué zonas de la imagen separa bien cada combinación?
        Guarda las figuras en outs/exercise_07/fig_unsupervised_XXX.png

    Respuesta:
        (Escribe aquí tu respuesta.)
    """
    image_rgb = cargar_imagen(file_donosti)
    descriptor = calcular_descriptores(image_rgb, use_color=True, use_texture=True)
    segmentation = segment_unsupervised(descriptor, numclasses=4)
    segmentation = skimage.transform.resize(
        segmentation, image_rgb.shape[:2], order=0, preserve_range=True
    )

    fig, ax = plt.subplots(2, 1, sharex=True, sharey=True, figsize=(6, 8))
    ax[0].imshow(image_rgb)
    ax[0].set_title("original")
    ax[1].imshow(segmentation, cmap="tab10")
    ax[1].set_title("segmentada (no supervisada)")
    fig.savefig(output_folder / "fig_unsupervised.png", dpi=150)
    mostrar()
    return segmentation


def do_test_supervised():
    """Segmentación supervisada marcando puntos de cada clase con el ratón.

    Ejercicio P07.03
    TODO:
        Marca con el ratón n_element_per_class puntos de cada una de las n_classes clases
        (p. ej. agua, playa, edificios, vegetación). Analiza la segmentación y el mapa de
        probabilidad. ¿Qué clases se confunden y por qué?
        Guarda las figuras en outs/exercise_07/fig_supervised_XXX.png

    Respuesta:
        (Escribe aquí tu respuesta.)
    """
    if not es_interactivo():
        print("Este ejercicio necesita ventanas (marcar puntos con el ratón): se omite.")
        return None

    image_rgb = cargar_imagen(file_donosti)
    descriptor = calcular_descriptores(image_rgb)
    n_element_per_class = 10
    n_classes = 4

    plt.figure()
    plt.imshow(image_rgb)
    selected_points = []
    y_class = []
    for i in range(n_classes):
        print(f"Selecciona {n_element_per_class} puntos para definir la clase {i}")
        points = plt.ginput(n_element_per_class, timeout=-1)
        # ginput devuelve (x=columna, y=fila) en la imagen original: pasamos a la rejilla M' x N'
        selected_points += [(y / STEP, x / STEP) for x, y in points]
        y_class += [i] * n_element_per_class

    model, scaler = generate_supervised_model(descriptor, selected_points, y_class)
    probability, segmentation = segment_supervised(descriptor, model, scaler)

    fig, ax = plt.subplots(3, 1, sharex=True, sharey=True, figsize=(6, 10))
    ax[0].imshow(
        image_rgb[: segmentation.shape[0] * STEP : STEP, : segmentation.shape[1] * STEP : STEP]
    )
    ax[0].set_title("original")
    ax[1].imshow(segmentation, cmap="tab10")
    ax[1].set_title("segmentada (supervisada)")
    ax[2].imshow(probability[:, :, 0])
    ax[2].set_title("probabilidad de la clase 0")
    fig.savefig(output_folder / "fig_supervised.png", dpi=150)
    mostrar()
    return segmentation


TESTS = {f.__name__: f for f in (do_test_descriptores, do_test_unsupervised, do_test_supervised)}

if __name__ == "__main__":
    ejecutar(TESTS, por_defecto=["do_test_descriptores"])
    esperar_usuario()
