"""Practice 6 (optional) · Unsupervised classification with K-Means (t01_unsupervised_classification.py).

Group: ________    Members: ________________________________

Extension practice: done if the schedule allows it.
The objects in an image are grouped according to their geometric descriptors (practice 5).

How to run it:
    uv run python -m src.exercise_06.t01_unsupervised_classification --list
    uv run python -m src.exercise_06.t01_unsupervised_classification --test do_test_kmeans

Answer each question in its ``Answer:`` block.
Figures are saved to ``outs/exercise_06/``.
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans

from src.exercise_05.t02_feature_extraction import extract_descriptors
from src.utils import data_path, load_image, output_dir
from src.utils.cli import run, wait_for_user
from src.utils.viz import show

file_shapes = data_path("color", "geometrias.png")

output_folder = output_dir(__file__)

AVAILABLE_DESCRIPTORS = ["Area", "Extent", "Solidity", "Eccentricity"]


def cluster_kmeans(descriptors, used_descriptors, number_of_clusters, normalize=False):
    """Apply K-Means to the ``used_descriptors`` columns; return labels 1..K."""
    x = descriptors[used_descriptors].to_numpy(dtype=float)
    if normalize:
        x = x / np.abs(x).max(axis=0)
    kmeans = KMeans(n_clusters=number_of_clusters, random_state=0, n_init=10).fit(x)
    return x, kmeans.labels_ + 1  # add one so that zero is the background


def plot_clusters(image_rgb, label_image, descriptors, clusters, x, used_descriptors, name):
    """Plot the 3D feature space and the image colored by cluster."""
    fig = plt.figure(figsize=(10, 4))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    ax.scatter(x[:, 0], x[:, 1], x[:, 2], c=clusters, edgecolor="k")
    ax.set_xlabel(used_descriptors[0])
    ax.set_ylabel(used_descriptors[1])
    ax.set_zlabel(used_descriptors[2])
    ax.set_title(f"K-Means with {clusters.max()} clusters")

    clustered_label_image = np.zeros_like(label_image)
    for label_val, cluster_val in zip(descriptors.index, clusters, strict=True):
        clustered_label_image[label_image == label_val] = cluster_val
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.imshow(image_rgb)
    ax2.imshow(clustered_label_image, alpha=0.6, cmap="tab10")
    ax2.set_axis_off()
    fig.tight_layout()
    fig.savefig(output_folder / f"{name}.png", dpi=150)
    show()


def do_test_kmeans():
    """K-Means on three geometric descriptors.

    Exercise P06.01
    TODO:
        The geometric descriptors of each blob are extracted and grouped with K-Means.
        Depending on the chosen descriptors, the distance between objects changes and so do
        the clusters. Analyze the code: it is the starting point of the following exercises.
        Change number_of_clusters: how does the result change?

    Answer:
        (Write your answer here.)
    """
    image_rgb = load_image(file_shapes)
    label_image, descriptors = extract_descriptors(image_rgb)

    used_descriptors = ["Extent", "Solidity", "Eccentricity"]  # choose only three
    number_of_clusters = 4
    x, clusters = cluster_kmeans(descriptors, used_descriptors, number_of_clusters)
    plot_clusters(image_rgb, label_image, descriptors, clusters, x, used_descriptors, "test_kmeans")
    return clusters


def do_test_kmeans_1():
    """Separating squares/circles from stars with K-Means.

    Exercise P06.02
    TODO:
        Choose a combination of descriptors that separates two classes:
        - squares and circles,
        - stars.
        Start from do_test_kmeans. Save the figures to outs/exercise_06/test_kmeans_1_XXX.png
        and explain the motivation of the code in the comments.

    Answer:
        (Write your answer here.)
    """


def do_test_kmeans_2():
    """Effect of descriptor normalization on K-Means.

    Exercise P06.03
    TODO:
        K-Means is affected by the scale of the descriptors: if one ranges from 0 to 1
        (eccentricity) and another from 0 to 10^6 (area), the latter dominates the distances.
        - Normalize the descriptor vector by dividing each descriptor by its maximum
          (normalize=True parameter of cluster_kmeans).
        - Choose a triplet of descriptors that includes the area.
        - Compare the results with and without normalization.
        Save the figures to outs/exercise_06/test_kmeans_2_XXX.png

    Answer:
        (Write your answer here.)
    """


TESTS = {f.__name__: f for f in (do_test_kmeans, do_test_kmeans_1, do_test_kmeans_2)}

if __name__ == "__main__":
    run(TESTS, defaults=["do_test_kmeans"])
    wait_for_user()
