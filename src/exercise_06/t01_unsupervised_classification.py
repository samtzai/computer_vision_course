"""Práctica 6 (opcional) · Clasificación no supervisada con K-Means (t01_unsupervised_classification.py).

Grupo: ________    Integrantes: ________________________________

Práctica de ampliación: se hace si el calendario lo permite.
Se agrupan los objetos de una imagen según sus descriptores geométricos (práctica 5).

Cómo ejecutarlo:
    uv run python -m src.exercise_06.t01_unsupervised_classification --list
    uv run python -m src.exercise_06.t01_unsupervised_classification --test do_test_kmeans

Responde a cada pregunta en su bloque ``Respuesta:``.
Las figuras se guardan en ``outs/exercise_06/``.
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans

from src.exercise_05.t02_feature_extraction import extraer_descriptores
from src.utils import cargar_imagen, data_path, output_dir
from src.utils.cli import ejecutar, esperar_usuario
from src.utils.viz import mostrar

file_geometrias = data_path("color", "geometrias.png")

output_folder = output_dir(__file__)

DESCRIPTORES_DISPONIBLES = ["Area", "Extent", "Solidity", "Eccentricity"]


def agrupar_kmeans(descriptores, used_descriptors, number_of_clusters, normalizar=False):
    """Aplica K-Means a las columnas ``used_descriptors``; devuelve etiquetas 1..K."""
    x = descriptores[used_descriptors].to_numpy(dtype=float)
    if normalizar:
        x = x / np.abs(x).max(axis=0)
    kmeans = KMeans(n_clusters=number_of_clusters, random_state=0, n_init=10).fit(x)
    return x, kmeans.labels_ + 1  # sumamos uno para que el cero sea el fondo


def pintar_clusters(image_rgb, label_image, descriptores, clusters, x, used_descriptors, nombre):
    """Dibuja el espacio de características 3D y la imagen coloreada por clúster."""
    fig = plt.figure(figsize=(10, 4))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    ax.scatter(x[:, 0], x[:, 1], x[:, 2], c=clusters, edgecolor="k")
    ax.set_xlabel(used_descriptors[0])
    ax.set_ylabel(used_descriptors[1])
    ax.set_zlabel(used_descriptors[2])
    ax.set_title(f"K-Means con {clusters.max()} clústeres")

    clustered_label_image = np.zeros_like(label_image)
    for label_val, cluster_val in zip(descriptores.index, clusters, strict=True):
        clustered_label_image[label_image == label_val] = cluster_val
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.imshow(image_rgb)
    ax2.imshow(clustered_label_image, alpha=0.6, cmap="tab10")
    ax2.set_axis_off()
    fig.tight_layout()
    fig.savefig(output_folder / f"{nombre}.png", dpi=150)
    mostrar()


def do_test_kmeans():
    """K-Means sobre tres descriptores geométricos.

    Ejercicio P06.01
    TODO:
        Se extraen los descriptores geométricos de cada blob y se agrupan con K-Means.
        Según los descriptores elegidos, la distancia entre objetos cambia y con ella los
        clústeres. Analiza el código: es el punto de partida de los ejercicios siguientes.
        Varía number_of_clusters: ¿cómo cambia el resultado?

    Respuesta:
        (Escribe aquí tu respuesta.)
    """
    image_rgb = cargar_imagen(file_geometrias)
    label_image, descriptores = extraer_descriptores(image_rgb)

    used_descriptors = ["Extent", "Solidity", "Eccentricity"]  # elige sólo tres
    number_of_clusters = 4
    x, clusters = agrupar_kmeans(descriptores, used_descriptors, number_of_clusters)
    pintar_clusters(
        image_rgb, label_image, descriptores, clusters, x, used_descriptors, "test_kmeans"
    )
    return clusters


def do_test_kmeans_1():
    """Separar cuadrados/círculos de estrellas con K-Means.

    Ejercicio P06.02
    TODO:
        Elige una combinación de descriptores que permita separar dos clases:
        - cuadrados y círculos,
        - estrellas.
        Parte de do_test_kmeans. Guarda las figuras en outs/exercise_06/test_kmeans_1_XXX.png
        y explica la motivación del código en los comentarios.

    Respuesta:
        (Escribe aquí tu respuesta.)
    """


def do_test_kmeans_2():
    """Efecto de la normalización de los descriptores en K-Means.

    Ejercicio P06.03
    TODO:
        K-Means se ve afectado por la escala de los descriptores: si uno va de 0 a 1
        (excentricidad) y otro de 0 a 10^6 (área), este último domina las distancias.
        - Normaliza el vector de descriptores dividiendo cada descriptor por su máximo
          (parámetro normalizar=True de agrupar_kmeans).
        - Elige un triplete de descriptores que incluya el área.
        - Compara los resultados con y sin normalizar.
        Guarda las figuras en outs/exercise_06/test_kmeans_2_XXX.png

    Respuesta:
        (Escribe aquí tu respuesta.)
    """


TESTS = {f.__name__: f for f in (do_test_kmeans, do_test_kmeans_1, do_test_kmeans_2)}

if __name__ == "__main__":
    ejecutar(TESTS, por_defecto=["do_test_kmeans"])
    esperar_usuario()
