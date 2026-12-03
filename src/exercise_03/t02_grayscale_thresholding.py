"""Practice 3 · Grayscale thresholding (t02_grayscale_thresholding.py).

Group: ________    Members: ________________________________

Manual threshold, Otsu's threshold and local (adaptive) threshold.

How to run it:
    uv run python -m src.exercise_03.t02_grayscale_thresholding --list
    uv run python -m src.exercise_03.t02_grayscale_thresholding --test do_test06

Answer each question in its ``Answer:`` block.
Figures are saved to ``outs/exercise_03/``.
"""

import numpy as np
from skimage.filters import threshold_local, threshold_otsu

from src.utils import data_path, load_image, output_dir, show_image
from src.utils.cli import run, wait_for_user

file_7seg = data_path("histograma", "Segmentos7.jpg")
file_sudoku = data_path("morfologicos", "sudoku.jpg")

output_folder = output_dir(__file__)


def load_7segments() -> np.ndarray:
    """Load the 7-segment display image in grayscale, with values 0-255."""
    img = load_image(file_7seg)
    if img.ndim == 3:
        img = img[:, :, 0]  # keep only channel 0
    return img.astype(float)


def do_test05():
    """Manual thresholding.

    Exercise P03.05
    TODO:
        Comment on what the code does. Observe the effect of changing th_value.
        Save the best image to outs/exercise_03/fig_test05.png

    Answer:
        (Write your answer here.)
    """
    img_in = load_7segments()
    show_image(img_in, "7 segments")

    th_value = 10
    binary_image = img_in > th_value
    show_image(binary_image, f"7 segments binarized with threshold {th_value:.2f}")


def do_test06():
    """Otsu thresholding.

    Exercise P03.06
    TODO:
        Comment on what the code does. How does Otsu choose the threshold from the histogram?
        Save the best image to outs/exercise_03/fig_test06.png

    Answer:
        (Write your answer here.)
    """
    img_in = load_7segments()
    show_image(img_in, "7 segments")

    th_value_otsu = threshold_otsu(img_in)
    binary_image = img_in > th_value_otsu
    show_image(binary_image, f"7 segments binarized with Otsu threshold {th_value_otsu:.2f}")


def do_test07():
    """Local (adaptive) thresholding.

    Exercise P03.07
    TODO:
        Comment on what the code does and the effect of block_size and offset.
        Display and save the local_thresh image. What does it represent?
        Save the best image to outs/exercise_03/fig_test07.png

    Answer:
        (Write your answer here.)
    """
    img_in = load_7segments()
    show_image(img_in, "7 segments")

    local_thresh = threshold_local(img_in, block_size=101, offset=10)
    binary_local = img_in > local_thresh
    show_image(binary_local, "7 segments binarized with a local threshold")


def do_test08():
    """Segmenting the sudoku digits.

    Exercise P03.08
    TODO:
        Using the sudoku.jpg image (file_sudoku) and the previous methods, segment the image
        as well as possible to separate the digits from the background.
        Explain the advantages and drawbacks of each method.
        Save the best image to outs/exercise_03/fig_test08.png

    Answer:
        (Write your answer here.)
    """


TESTS = {f.__name__: f for f in (do_test05, do_test06, do_test07, do_test08)}

if __name__ == "__main__":
    run(TESTS, defaults=["do_test05"])
    wait_for_user()
