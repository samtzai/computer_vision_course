"""Practice 7 (optional) · Color and texture descriptors (t01_feature_extraction_classification.py).

Group: ________    Members: ________________________________

Extension practice: done if the schedule allows it.
An M x N x 3 image is converted into an M' x N' x K descriptor image, where each
"pixel" describes a window of the image:

1) Color descriptor: mean and standard deviation of the Lab channels in the window.
2) Texture descriptor: histogram of uniform LBP (Local Binary Patterns).

With these descriptors the image is segmented in an unsupervised way (K-Means) and in a
supervised way (Random Forest, clicking points of each class with the mouse).

How to run it:
    uv run python -m src.exercise_07.t01_feature_extraction_classification --list
    uv run python -m src.exercise_07.t01_feature_extraction_classification --test do_test_descriptors

Answer each question in its ``Answer:`` block.
Figures are saved to ``outs/exercise_07/``.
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

from src.utils import data_path, load_image, output_dir
from src.utils.cli import run, wait_for_user
from src.utils.viz import is_interactive, show

file_donosti = data_path("color", "donosti.jpg")

output_folder = output_dir(__file__)

WINDOW_SIZE = 48
STEP = 8
RADIUS_LBP = 4
N_POINTS_LBP = 8 * RADIUS_LBP
N_BINS_LBP = N_POINTS_LBP + 2  # "uniform" LBP takes P + 2 different values


def uniform_lbp_descriptor(image_rgb, radius=RADIUS_LBP, n_points=N_POINTS_LBP):
    """Compute the uniform LBP of each channel: return an M x N x 3 image."""
    # LBP compares intensities between neighbors: integer images (uint8) are recommended
    image = skimage.util.img_as_ubyte(image_rgb)
    return np.stack(
        [ft.local_binary_pattern(image[:, :, c], n_points, radius, "uniform") for c in range(3)],
        axis=-1,
    )


def extract_image_descriptor_lbp(descriptor_lbp, window_size=WINDOW_SIZE, step=STEP):
    """LBP histogram per window and channel: return M' x N' x (3 * N_BINS_LBP)."""
    m2 = descriptor_lbp.shape[0] // step
    n2 = descriptor_lbp.shape[1] // step
    descriptor = np.zeros((m2, n2, N_BINS_LBP * 3))
    for i in range(m2):
        for j in range(n2):
            window = descriptor_lbp[
                i * step : i * step + window_size, j * step : j * step + window_size
            ]
            for c in range(3):
                hist, _ = np.histogram(window[:, :, c], N_BINS_LBP, (0, N_BINS_LBP), density=True)
                descriptor[i, j, c * N_BINS_LBP : (c + 1) * N_BINS_LBP] = hist
    return descriptor


def extract_image_descriptor_mean_var(image, window_size=WINDOW_SIZE, step=STEP):
    """Mean and standard deviation per window and channel: return M' x N' x 6."""
    m2 = image.shape[0] // step
    n2 = image.shape[1] // step
    descriptor = np.zeros((m2, n2, 6))
    for i in range(m2):
        for j in range(n2):
            window = image[i * step : i * step + window_size, j * step : j * step + window_size]
            for c in range(3):
                descriptor[i, j, 2 * c] = window[:, :, c].mean()
                descriptor[i, j, 2 * c + 1] = window[:, :, c].std()
    return descriptor


def compute_descriptors(image_rgb, use_color=True, use_texture=True):
    """Concatenate the color (Lab) and/or texture (LBP) descriptors of the image."""
    parts = []
    if use_color:
        parts.append(extract_image_descriptor_mean_var(rgb2lab(image_rgb)))
    if use_texture:
        parts.append(extract_image_descriptor_lbp(uniform_lbp_descriptor(image_rgb)))
    return np.concatenate(parts, axis=-1)


def segment_unsupervised(image_descriptor, numclasses, normalize_data=True):
    """Segment with K-Means; return an M' x N' label image."""
    x = image_descriptor.reshape(-1, image_descriptor.shape[2])
    if normalize_data:
        x = StandardScaler().fit_transform(x)
    segmented = KMeans(n_clusters=numclasses, random_state=0, n_init=10).fit_predict(x)
    return segmented.reshape(image_descriptor.shape[:2])


def generate_supervised_model(image_descriptor, selected_points, y_class, normalize_data=True):
    """Train a Random Forest with the descriptors of the given (row, column) points."""
    x = np.array([image_descriptor[int(r), int(c), :] for r, c in selected_points])
    scaler = StandardScaler().fit(x) if normalize_data else None
    if scaler is not None:
        x = scaler.transform(x)
    model = RandomForestClassifier(random_state=0).fit(x, y_class)
    return model, scaler


def segment_supervised(image_descriptor, model, scaler=None):
    """Return (M' x N' x C probability map, M' x N' segmentation)."""
    x = image_descriptor.reshape(-1, image_descriptor.shape[2])
    if scaler is not None:
        x = scaler.transform(x)
    probability = model.predict_proba(x)
    segmentation = model.predict(x)
    shape = image_descriptor.shape[:2]
    return probability.reshape(*shape, probability.shape[1]), segmentation.reshape(shape)


def do_test_descriptors():
    """Visualizing the LBP (texture) and Lab (color) descriptors.

    Exercise P07.01
    TODO:
        Analyze the code and the figures: what information does each descriptor provide?
        What is the effect of WINDOW_SIZE and STEP?

    Answer:
        (Write your answer here.)
    """
    image_rgb = load_image(file_donosti)
    lbp = uniform_lbp_descriptor(image_rgb)
    fig, ax = plt.subplots(4, 1, sharex=True, sharey=True, figsize=(6, 10))
    ax[0].imshow(image_rgb)
    ax[0].set_title("Original")
    for c in range(3):
        ax[c + 1].imshow(lbp[:, :, c], cmap="jet")
        ax[c + 1].set_title(f"LBP channel {c}")
    fig.savefig(output_folder / "fig_descriptors_lbp.png", dpi=150)
    show()

    color = extract_image_descriptor_mean_var(rgb2lab(image_rgb))
    fig, ax = plt.subplots(3, 2, sharex=True, sharey=True, figsize=(8, 8))
    for c, name in enumerate("Lab"):
        ax[c][0].imshow(color[:, :, 2 * c])
        ax[c][0].set_title(f"Mean {name}")
        ax[c][1].imshow(color[:, :, 2 * c + 1])
        ax[c][1].set_title(f"Std. dev. {name}")
    fig.savefig(output_folder / "fig_descriptors_lab.png", dpi=150)
    show()


def do_test_unsupervised():
    """Unsupervised segmentation (K-Means) with color and texture descriptors.

    Exercise P07.02
    TODO:
        Change the number of classes and the combination of descriptors (use_color,
        use_texture). Which areas of the image does each combination separate well?
        Save the figures to outs/exercise_07/fig_unsupervised_XXX.png

    Answer:
        (Write your answer here.)
    """
    image_rgb = load_image(file_donosti)
    descriptor = compute_descriptors(image_rgb, use_color=True, use_texture=True)
    segmentation = segment_unsupervised(descriptor, numclasses=4)
    segmentation = skimage.transform.resize(
        segmentation, image_rgb.shape[:2], order=0, preserve_range=True
    )

    fig, ax = plt.subplots(2, 1, sharex=True, sharey=True, figsize=(6, 8))
    ax[0].imshow(image_rgb)
    ax[0].set_title("original")
    ax[1].imshow(segmentation, cmap="tab10")
    ax[1].set_title("segmented (unsupervised)")
    fig.savefig(output_folder / "fig_unsupervised.png", dpi=150)
    show()
    return segmentation


def do_test_supervised():
    """Supervised segmentation by clicking points of each class with the mouse.

    Exercise P07.03
    TODO:
        Click n_element_per_class points of each of the n_classes classes with the mouse
        (e.g. water, beach, buildings, vegetation). Analyze the segmentation and the
        probability map. Which classes are confused and why?
        Save the figures to outs/exercise_07/fig_supervised_XXX.png

    Answer:
        (Write your answer here.)
    """
    if not is_interactive():
        print("This exercise needs windows (clicking points with the mouse): skipped.")
        return None

    image_rgb = load_image(file_donosti)
    descriptor = compute_descriptors(image_rgb)
    n_element_per_class = 10
    n_classes = 4

    plt.figure()
    plt.imshow(image_rgb)
    selected_points = []
    y_class = []
    for i in range(n_classes):
        print(f"Select {n_element_per_class} points to define class {i}")
        points = plt.ginput(n_element_per_class, timeout=-1)
        # ginput returns (x=column, y=row) in the original image: map them to the M' x N' grid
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
    ax[1].set_title("segmented (supervised)")
    ax[2].imshow(probability[:, :, 0])
    ax[2].set_title("probability of class 0")
    fig.savefig(output_folder / "fig_supervised.png", dpi=150)
    show()
    return segmentation


TESTS = {f.__name__: f for f in (do_test_descriptors, do_test_unsupervised, do_test_supervised)}

if __name__ == "__main__":
    run(TESTS, defaults=["do_test_descriptors"])
    wait_for_user()
