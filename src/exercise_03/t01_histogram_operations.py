"""Practice 3 · Histogram operations (t01_histogram_operations.py).

Group: ________    Members: ________________________________

Histogram, stretching, equalization and adaptive equalization (CLAHE).
The theory is in ``src/exercise_03/readme_exercise.md``.

How to run it:
    uv run python -m src.exercise_03.t01_histogram_operations --list
    uv run python -m src.exercise_03.t01_histogram_operations --test do_test02

Answer each question in its ``Answer:`` block.
Figures are saved to ``outs/exercise_03/``.
"""

import matplotlib.pyplot as plt
import numpy as np
import skimage.exposure

from src.utils import data_path, load_image, output_dir, show_image
from src.utils.cli import run, wait_for_user
from src.utils.viz import show

file_histo = data_path("histograma", "cerebro_1.jpg")
file_sudoku = data_path("morfologicos", "sudoku.jpg")

output_folder = output_dir(__file__)


def stretch_histogram(img_in: np.ndarray, min_out: float = 0, max_out: float = 255) -> np.ndarray:
    r"""Linear histogram stretching.

    .. math:: I_o = (I_i - \min_i)\,\frac{\max_o - \min_o}{\max_i - \min_i} + \min_o
    """
    img_in = img_in.astype(float)
    min_in = img_in.min()
    max_in = img_in.max()
    return (img_in - min_in) * ((max_out - min_out) / (max_in - min_in)) + min_out


def do_test01():
    """Computing and displaying a histogram.

    Exercise P03.01
    TODO:
        Comment on what you observe in the histogram distribution.

    Answer:
        (Write your answer here.)
    """
    img_in = load_image(file_histo, as_gray=True)  # float in [0, 1]
    show_image(img_in, "Brain")

    # With numpy
    hist, _ = np.histogram(img_in.ravel(), 256, (0, 1.0))
    plt.figure()
    plt.plot(hist)
    plt.title("Histogram (numpy)")
    plt.savefig(output_folder / "fig_test01_histogram.png", dpi=150)
    show()

    # With matplotlib
    plt.figure()
    plt.hist(img_in.ravel() * 255, 256, (0, 256), color="r")
    plt.xlim((0, 256))
    plt.title("Histogram (matplotlib)")
    show()


def do_test02():
    """Histogram stretching, equalization and adaptive equalization (CLAHE).

    Exercise P03.02
    TODO:
        Comment on what you observe in the histogram distribution at each step.

    Answer:
        (Write your answer here.)
    """
    img_in = load_image(file_histo)
    if img_in.ndim == 3:
        img_in = np.average(img_in, axis=-1)  # convert to grayscale (0-255)

    # Manual stretching and stretching with skimage
    img_stretched = stretch_histogram(img_in, 0, 255)
    img_stretched2 = skimage.exposure.rescale_intensity(img_in, out_range=(0, 255))
    print(
        "Maximum difference between both stretchings:", np.abs(img_stretched - img_stretched2).max()
    )

    # Histogram equalization
    img_equ = (skimage.exposure.equalize_hist(img_in) * 255).astype("uint8")

    # Adaptive histogram equalization (CLAHE)
    img_adapt_equ = skimage.exposure.equalize_adapthist(
        img_in.astype(float) / 255, kernel_size=None, clip_limit=0.01, nbins=256
    )

    fig = plt.figure(figsize=(10, 3))
    for i, (img, title, color) in enumerate(
        (
            (img_in, "original", "b"),
            (img_stretched2, "stretched", "r"),
            (img_equ, "equalized", "g"),
            (img_adapt_equ * 255, "CLAHE", "k"),
        )
    ):
        plt.subplot(1, 4, i + 1)
        plt.hist(img.ravel(), 256, (0, 256), color=color)
        plt.title(title)
    fig.savefig(output_folder / "fig_test02_histograms.png", dpi=150)
    show()

    fig = plt.figure(figsize=(10, 3))
    for i, (img, title, vmax) in enumerate(
        (
            (img_in, "original", 255),
            (img_stretched2, "stretched", 255),
            (img_equ, "equalized", 255),
            (img_adapt_equ, "CLAHE", 1),
        )
    ):
        plt.subplot(1, 4, i + 1)
        plt.imshow(img, cmap="gray", vmin=0, vmax=vmax)
        plt.title(title)
        plt.axis("off")
    fig.savefig(output_folder / "fig_test02_images.png", dpi=150)
    show()


def do_test03():
    """Histogram of the sudoku image.

    Exercise P03.03
    TODO:
        Repeat do_test02 with the sudoku.jpg image (file_sudoku):
        - Extract and display the histograms of the original, stretched and equalized images.
        - Analyze the use of CLAHE (equalize_adapthist) on this image.
        - Save the figures to outs/exercise_03/fig_test03_XXX.png

    Answer:
        (Comment on the results.)
    """


def do_test04():
    """Histogram of a medical image of your choice.

    Exercise P03.04
    TODO:
        Complete do_test02 with a medical image of your choice (copy it into data/):
        - Extract and display the histograms of the original, stretched and equalized images.
        - Analyze the use of CLAHE on this image.
        - Save the figures to outs/exercise_03/fig_test04_XXX.png

    Answer:
        (Comment on the results.)
    """


TESTS = {f.__name__: f for f in (do_test01, do_test02, do_test03, do_test04)}

if __name__ == "__main__":
    run(TESTS, defaults=["do_test01", "do_test02"])
    wait_for_user()
