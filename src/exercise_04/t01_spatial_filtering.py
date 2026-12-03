"""Practice 4 · Spatial filtering (t01_spatial_filtering.py).

Group: ________    Members: ________________________________

Convolution, linear (mean, Gaussian) and non-linear (median) smoothing filters,
sharpening (unsharp masking), gradient (Sobel), Canny and Frangi.

How to run it:
    uv run python -m src.exercise_04.t01_spatial_filtering --list
    uv run python -m src.exercise_04.t01_spatial_filtering --test do_test_image_gradient

Answer each question in its ``Answer:`` block.
Figures are saved to ``outs/exercise_04/``.
"""

import numpy as np
import scipy.ndimage
import skimage.color
import skimage.filters

from src.utils import data_path, load_image, output_dir, show_image, show_images
from src.utils.cli import run, wait_for_user

file_butterfly = data_path("morfologicos", "mariposa.jpg")
file_butterfly_noisy = data_path("morfologicos", "mariposa_noisy.jpg")
file_sudoku = data_path("morfologicos", "sudoku.jpg")
file_windows = data_path("morfologicos", "windows.jpg")

# TODO (do_test_frangi): choose an image with thin structures (vessels, cracks, cables...)
FRANGI_FILE = "morfologicos/windows.jpg"

output_folder = output_dir(__file__)

# Sobel kernels (normalized as in skimage.filters.sobel_h / sobel_v)
SOBEL_H = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]]) / 4.0
SOBEL_V = SOBEL_H.T


def add_noise_to_image(noise_typ, image):
    """Add noise to a float image in [0, 1]: "gauss", "s&p", "poisson" or "speckle"."""
    rng = np.random.default_rng()
    image_shape = image.shape
    is_color = image.ndim == 3

    if noise_typ == "gauss":
        mean = 0
        var = 0.1
        sigma = var**0.5
        if is_color:
            row, col, ch = image_shape
            gauss = rng.normal(mean, sigma, (row, col, ch))
        else:
            row, col = image_shape
            gauss = rng.normal(mean, sigma, (row, col))
        noisy = image + gauss
        return noisy

    elif noise_typ == "s&p":
        s_vs_p = 0.5
        amount = 0.01
        out = np.copy(image)

        # Salt mode
        num_salt = np.ceil(amount * image.size * s_vs_p)
        coords = tuple(rng.integers(0, i, int(num_salt)) for i in image.shape)
        out[coords] = 1

        # Pepper mode
        num_pepper = np.ceil(amount * image.size * (1.0 - s_vs_p))
        coords = tuple(rng.integers(0, i, int(num_pepper)) for i in image.shape)
        out[coords] = 0
        return out

    elif noise_typ == "poisson":
        vals = len(np.unique(image))
        vals = 2 ** np.ceil(np.log2(vals))
        noisy = rng.poisson(image * vals) / float(vals)
        return noisy

    elif noise_typ == "speckle":
        if is_color:
            row, col, ch = image_shape
            gauss = rng.normal(0.0, 1.0, (row, col, ch))
        else:
            row, col = image_shape
            gauss = rng.normal(0.0, 1.0, (row, col))
        noisy = image + image * gauss
        return noisy

    raise ValueError(f"Unknown noise type: {noise_typ}")


def do_test_linear_filter_effects():
    """Linear filters by correlation: square mean, cross-shaped mean and horizontal edge.

    Exercise P04.01
    TODO:
        Run the code and explain the effect of each filter (A, B and C) on the image.
        Why are filters A and B divided by the sum of their coefficients and C is not?

    Answer:
        (Write your answer here.)
    """
    img_in = load_image(file_butterfly_noisy)
    # Convert to grayscale (it can also be applied in color or on the L channel)
    img_gray = skimage.color.rgb2gray(img_in)

    # Square mean filter
    filter_a = np.ones((3, 3))
    filter_a = filter_a / filter_a.sum()
    # Cross-shaped mean filter (3x3 disk)
    filter_b = np.array([[0.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.0]])
    filter_b = filter_b / filter_b.sum()
    # Horizontal edge extraction filter (vertical derivative)
    filter_c = np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -1.0, -1.0]])

    show_images(
        [filter_a, filter_b, filter_c],
        ("filter A", "filter B", "filter C"),
        3,
        1,
        rescale_colors=False,
    )

    image_fa = scipy.ndimage.correlate(img_gray, filter_a)
    image_fb = scipy.ndimage.correlate(img_gray, filter_b)
    image_fc = scipy.ndimage.correlate(img_gray, filter_c)

    show_images(
        [img_gray, image_fa, image_fb, image_fc],
        ("Original", "filter A", "filter B", "filter C"),
        4,
        1,
        rescale_colors=False,
        save_figure=True,
        figure_save_path=output_folder / "fig_linear_filter_effects.png",
    )


def do_test_image_restoration():
    """Restoring a noisy image.

    skimage provides filtering functions that apply the filters directly:
    https://scikit-image.org/docs/stable/api/skimage.filters.html

    Exercise P04.02
    TODO:
        Apply Gaussian and median filters to the noisy butterfly image
        (file_butterfly_noisy); display the result and choose the filters that restore it best.
        Try different filter sizes and analyze the results.
        You can also add noise yourself to file_butterfly with add_noise_to_image().
        Which filters work best? Why?
        Save the figures to outs/exercise_04/fig_image_restoration_XXX.png

    Answer:
        (Write your answer here.)
    """


def do_test_image_sharpening():
    """Sharpening an image.

    By combining Gaussian filters we can extract the high frequencies of the image
    (edges) and add them to the original image: I_sharp = I + k * (I - G_sigma * I).

    Exercise P04.03
    TODO:
        Select a slightly blurry image.
        Apply the filter combinations needed to sharpen it and explain the process.
        Save the figures to outs/exercise_04/fig_image_sharpening_XXX.png

    Answer:
        (Write your answer here.)
    """


def do_test_image_gradient():
    """Image gradient with the Sobel filter.

    Exercise P04.04
    TODO:
        For the sudoku image:
        - Compute and display the horizontal and vertical gradients with the Sobel filter
          (use scipy.ndimage.convolve() with SOBEL_H and SOBEL_V).
        - Compute and display the magnitude and the angle of the gradient.
        Save the figures to outs/exercise_04/fig_image_gradient_XXX.png

    Answer:
        (Write your answer here.)
    """
    img_in = load_image(file_sudoku, as_gray=True)
    show_image(img_in, "Original image")

    print("Horizontal Sobel kernel (horizontal edges, Gy):\n", SOBEL_H)
    print("Vertical Sobel kernel (vertical edges, Gx):\n", SOBEL_V)


def do_test_canny():
    """Canny edge detector.

    Exercise P04.05
    TODO:
        Apply skimage.feature.canny to the sudoku image.
        Analyze the effect of its parameters (sigma, low_threshold, high_threshold).
        Save the image that best isolates the edges to outs/exercise_04/fig_canny_XXX.png

    Answer:
        (Write your answer here.)
    """
    img_in = load_image(file_sudoku, as_gray=True)
    show_image(img_in, "Original image")


def do_test_frangi():
    """Frangi filter (enhancement of tubular structures).

    Exercise P04.06
    TODO:
        Choose an image (FRANGI_FILE) and apply skimage.filters.frangi.
        Analyze the effect of its parameters (sigmas, black_ridges).
        Save the image that best isolates the structures to outs/exercise_04/fig_frangi_XXX.png

    Answer:
        (Write your answer here.)
    """
    img_in = load_image(data_path(*FRANGI_FILE.split("/")), as_gray=True)
    show_image(img_in, "Original image")


TESTS = {
    f.__name__: f
    for f in (
        do_test_linear_filter_effects,
        do_test_image_restoration,
        do_test_image_sharpening,
        do_test_image_gradient,
        do_test_canny,
        do_test_frangi,
    )
}

if __name__ == "__main__":
    run(TESTS, defaults=["do_test_linear_filter_effects"])
    wait_for_user()
