"""Practice 6 (optional) · Supervised classification with kNN (t02_supervised_classification.py).

Group: ________    Members: ________________________________

Extension practice: done if the schedule allows it.
A classifier is trained with two labeled images (class A: circles and squares;
class B: stars) and the objects of a third image are classified.

How to run it:
    uv run python -m src.exercise_06.t02_supervised_classification --list
    uv run python -m src.exercise_06.t02_supervised_classification --test do_test_knn

Answer each question in its ``Answer:`` block.
Figures are saved to ``outs/exercise_06/``.
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import OneHotEncoder

from src.exercise_05.t02_feature_extraction import extract_descriptors
from src.utils import data_path, load_image, output_dir
from src.utils.cli import run, wait_for_user
from src.utils.viz import show

file_shapes = data_path("color", "geometrias.png")
file_shapes_rescaled = data_path("color", "geometrias_rescalada.png")
file_shapes_circles_squares = data_path("color", "geometrias_circulos_cuadrados.png")
file_shapes_stars = data_path("color", "geometrias_estrellas.png")

output_folder = output_dir(__file__)

CLASSES = ["circle/square", "star"]


def prepare_training():
    """Return X_train (n_samples, n_descriptors) and y_train (n_samples,) with classes 0/1."""
    _, desc_a = extract_descriptors(load_image(file_shapes_circles_squares))
    _, desc_b = extract_descriptors(load_image(file_shapes_stars))
    x_train = np.vstack((desc_a.to_numpy(dtype=float), desc_b.to_numpy(dtype=float)))
    y_train = np.concatenate((np.zeros(len(desc_a), dtype=int), np.ones(len(desc_b), dtype=int)))
    return x_train, y_train


def classify_image(model, file_test, figure_name, scaler=None):
    """Train ``model``, classify the objects of ``file_test`` and plot the result."""
    x_train, y_train = prepare_training()
    image_rgb = load_image(file_test)
    label_image, desc_test = extract_descriptors(image_rgb)
    x_test = desc_test.to_numpy(dtype=float)

    if scaler is not None:
        x_train = scaler.fit_transform(x_train)
        x_test = scaler.transform(x_test)

    model.fit(x_train, y_train)  # TRAINING
    y_pred = model.predict(x_test)  # CLASSIFICATION
    print("Predicted class per object:", [CLASSES[c] for c in y_pred])

    predicted_label_image = np.zeros_like(label_image)
    for blob_index, predicted_class in zip(desc_test.index, y_pred, strict=True):
        predicted_label_image[label_image == blob_index] = predicted_class + 1  # 0 = background

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.imshow(image_rgb)
    ax.imshow(predicted_label_image, alpha=0.6, cmap="brg")
    ax.set_title("1 = circle/square, 2 = star")
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(output_folder / f"{figure_name}.png", dpi=150)
    show()
    return y_pred


def do_test_knn():
    """kNN trained with circles/squares (class A) and stars (class B).

    Exercise P06.04
    TODO:
        The geometric descriptors of the blobs of two images are extracted:
        circles and squares (class A) and stars (class B), and a kNN is trained.
        Analyze the code: it is the starting point of the following exercises.
        What shape do X_train and y_train have? What is one-hot encoding and when is it needed?

    Answer:
        (Write your answer here.)
    """
    # With more than two classes, the class is usually encoded as a one-hot vector:
    # class 0 = [1, 0], class 1 = [0, 1]; (dog, cat, bear) = [1,0,0], [0,1,0], [0,0,1].
    # scikit-learn accepts integer labels directly, so here we only show it.
    _, y_train = prepare_training()
    print(OneHotEncoder(sparse_output=False).fit_transform(y_train.reshape(-1, 1))[:3])

    return classify_image(KNeighborsClassifier(n_neighbors=3), file_shapes, "test_knn")


def do_test_knn_1():
    """kNN on data with a domain shift (rescaled image).

    Exercise P06.05
    TODO:
        The test image is now rescaled: the classifier works with unseen data and with a
        domain shift (slightly larger objects). Since the area is the descriptor with the
        largest range, it dominates the kNN distances.
        Correct the dominance of the area by normalizing the descriptors, by hand or with
        sklearn.preprocessing.MinMaxScaler / StandardScaler (scaler parameter of
        classify_image).
        Save the results to outs/exercise_06/test_knn_1_XXX.png

    Answer:
        (Compare the result with and without normalization and explain why it changes.)
    """
    return classify_image(
        KNeighborsClassifier(n_neighbors=3), file_shapes_rescaled, "test_knn_1_not_normalized"
    )


def do_test_knn_2():
    """Changing the classifier (Naive Bayes or another one).

    Exercise P06.06
    TODO:
        scikit-learn lets you change the classifier simply by changing the constructor.
        Repeat the previous exercise with a Naive Bayes classifier
        (sklearn.naive_bayes.GaussianNB) or any other you like (tree, SVM, random forest).
        Save the results to outs/exercise_06/test_knn_2_XXX.png

    Answer:
        (Compare the classifiers.)
    """


TESTS = {f.__name__: f for f in (do_test_knn, do_test_knn_1, do_test_knn_2)}

if __name__ == "__main__":
    run(TESTS, defaults=["do_test_knn"])
    wait_for_user()
