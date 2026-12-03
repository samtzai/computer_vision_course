"""Practice 7 (optional) · Segmenting one class by color and texture (t02_feature_extraction_classification.py).

Group: ________    Members: ________________________________

Extension practice: done if the schedule allows it.
Using the functions in ``t01_feature_extraction_classification.py``, build an algorithm
that segments ONE class of the Donostia image: forest, buildings, beach or water.

How to run it:
    uv run python -m src.exercise_07.t02_feature_extraction_classification

Answer each question in its ``Answer:`` block.
Figures are saved to ``outs/exercise_07/``.
"""

import numpy as np

from src.exercise_07.t01_feature_extraction_classification import (
    STEP,
    extract_image_descriptor_mean_var,
    generate_supervised_model,
    segment_supervised,
)
from src.utils import data_path, load_image, output_dir, show_images
from src.utils.cli import run, wait_for_user

file_donosti = data_path("color", "donosti.jpg")

output_folder = output_dir(__file__)

# TODO: define rectangles (row_start, row_end, col_start, col_end) in pixels of the original
# image with examples of the chosen class (TARGET_CLASS) and of the "rest".
TARGET_CLASS = "water"
ROIS_CLASS = [(0, 0, 0, 0)]
ROIS_REST = [(0, 0, 0, 0)]


def points_from_rois(rois, step=STEP):
    """Convert rectangles of the original image into (row, col) points of the grid."""
    points = []
    for r0, r1, c0, c1 in rois:
        for r in range(r0 // step, max(r0 // step + 1, r1 // step)):
            for c in range(c0 // step, max(c0 // step + 1, c1 // step)):
                points.append((r, c))
    return points


def do_test_segment_class():
    """Binary segmentation of one class (forest, buildings, beach or water).

    Exercise P07.04
    TODO:
        - Choose the class to segment (TARGET_CLASS) and define ROIS_CLASS and ROIS_REST with
          examples of that class and of the rest of the image.
        - For simplicity, focus on the color descriptors (Lab mean and standard deviation);
          as an improvement, add the texture descriptors (LBP) and compare.
        - Train the model, segment the image and save the resulting mask to
          outs/exercise_07/fig_segmentation_<class>.png
        - Explain the code and analyze the errors (false positives and false negatives).

    Answer:
        (Write your answer here.)
    """
    from skimage.color import rgb2lab

    image_rgb = load_image(file_donosti)
    descriptor = extract_image_descriptor_mean_var(rgb2lab(image_rgb))

    class_points = points_from_rois(ROIS_CLASS)
    rest_points = points_from_rois(ROIS_REST)
    if ROIS_CLASS == [(0, 0, 0, 0)] or ROIS_REST == [(0, 0, 0, 0)]:
        print("Define ROIS_CLASS and ROIS_REST first (see TODO).")
        return None

    y = [1] * len(class_points) + [0] * len(rest_points)
    model, scaler = generate_supervised_model(descriptor, class_points + rest_points, y)
    probability, segmentation = segment_supervised(descriptor, model, scaler)
    mask = segmentation.astype(bool)
    show_images(
        [
            image_rgb[: segmentation.shape[0] * STEP : STEP, : segmentation.shape[1] * STEP : STEP],
            mask,
            probability[:, :, 1],
        ],
        ["original", f"{TARGET_CLASS} mask", "probability"],
        3,
        1,
        save_figure=True,
        figure_save_path=output_folder / f"fig_segmentation_{TARGET_CLASS}.png",
    )
    print(f"Fraction of the image segmented as {TARGET_CLASS}: {np.mean(mask):.2%}")
    return mask


TESTS = {"do_test_segment_class": do_test_segment_class}

if __name__ == "__main__":
    run(TESTS)
    wait_for_user()
