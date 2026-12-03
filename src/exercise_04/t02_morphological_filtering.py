"""Practice 4 · Morphological filtering (t02_morphological_filtering.py).

Group: ________    Members: ________________________________

Erosion, dilation, opening and closing on binary and grayscale images.

How to run it:
    uv run python -m src.exercise_04.t02_morphological_filtering --list
    uv run python -m src.exercise_04.t02_morphological_filtering --test do_test_gray_morphology

Answer each question in its ``Answer:`` block.
Figures are saved to ``outs/exercise_04/``.
"""

import skimage.color
import skimage.filters
from skimage.morphology import closing, disk, footprint_rectangle  # noqa: F401  (for students)

from src.utils import data_path, load_image, output_dir, show_images
from src.utils.cli import run, wait_for_user

file_sudoku = data_path("morfologicos", "sudoku.jpg")
file_windows = data_path("morfologicos", "windows.jpg")

output_folder = output_dir(__file__)


def binary_sudoku():
    """Return the grayscale sudoku image and its adaptive binarization (digits = True)."""
    image_gray = load_image(file_sudoku, as_gray=True)
    img_threshold = skimage.filters.threshold_local(image_gray, 65, offset=0)
    return image_gray, image_gray < img_threshold


def do_test_binary_morphology_filter_1():
    """Erosion, dilation, opening and closing on a binary image.

    Exercise P04.07
    TODO:
        On the binary image apply, with three structuring-element sizes (including
        rectangular elements, footprint_rectangle((height, width)), and disks, disk(r)):
        - an erosion filter,
        - a dilation filter,
        - an opening filter,
        - a closing filter.
        Save the images to outs/exercise_04/binary_morphology_filter_1_XXX.png

    Answer:
        (Describe the effect of each operation and of the size/shape of the structuring element.)
    """
    image_gray, image_binary_adaptive = binary_sudoku()
    show_images([image_gray, image_binary_adaptive], ["orig", "binary"], 2, 1)


def do_test_gray_morphology():
    """Grayscale morphology: estimating and correcting non-uniform illumination.

    Exercise P04.08
    TODO:
        Morphological operations can isolate the background (the non-uniform illumination).
        A closing with a large structuring element removes the dark digits and leaves only
        the background; dividing (or subtracting) the image by that background corrects the
        illumination. Review the code and try different structuring elements (sizes and
        shapes, e.g. footprint_rectangle((1, 9)) and footprint_rectangle((9, 1))).
        Save the figures to outs/exercise_04/gray_morphology_XXX.png

    Answer:
        (Write your answer here.)
    """
    image_gray = load_image(file_sudoku, as_gray=True)
    background = closing(image_gray, footprint_rectangle((9, 9)))
    corrected = image_gray / (background + 0.001)

    show_images(
        [image_gray, background, corrected],
        ["orig", "background (9x9 closing)", "corrected"],
        3,
        1,
        save_figure=True,
        figure_save_path=output_folder / "gray_morphology_closing_9x9.png",
    )


def do_test_binary_morphology_filter_2():
    """Chain of morphological filters to isolate the sudoku digits and grid.

    Exercise P04.09
    TODO:
        On the binary image, design the most suitable chain of filters to keep only the
        sudoku numbers and the grid. Remember that you can combine the results of
        different filters with logical operations.
        - Explain the process.
        - Does applying grayscale morphological filters before thresholding help?
        Save the images to outs/exercise_04/binary_morphology_filter_2_XXX.png

    Answer:
        (Write your answer here.)
    """
    image_gray, image_binary_adaptive = binary_sudoku()
    show_images([image_gray, image_binary_adaptive], ["orig", "binary"], 2, 1)


TESTS = {
    f.__name__: f
    for f in (
        do_test_binary_morphology_filter_1,
        do_test_gray_morphology,
        do_test_binary_morphology_filter_2,
    )
}

if __name__ == "__main__":
    run(TESTS, defaults=["do_test_gray_morphology"])
    wait_for_user()
