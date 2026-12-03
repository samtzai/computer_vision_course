"""Practice 3 · Color thresholding and color models (t03_color_thresholding.py).

Group: ________    Members: ________________________________

RGB, HSV and CIELab color models and segmentation by thresholding each channel.

How to run it:
    uv run python -m src.exercise_03.t03_color_thresholding --list
    uv run python -m src.exercise_03.t03_color_thresholding --test do_test12

Answer each question in its ``Answer:`` block.
Figures are saved to ``outs/exercise_03/``.
"""

import numpy as np
import skimage.color

from src.utils import data_path, load_image, output_dir, show_image, show_images
from src.utils.cli import run, wait_for_user

file_still_life = data_path("color", "bodegon.png")
file_apples = data_path("color", "Manzanas.jpg")

output_folder = output_dir(__file__)


def _rgb_channels(img_in):
    return img_in[:, :, 0], img_in[:, :, 1], img_in[:, :, 2]


def do_test09():
    """RGB channels shown separately.

    Exercise P03.09
    TODO:
        Comment on what the code does. Why does each channel appear in gray in the first figure?
        Save the best image to outs/exercise_03/fig_test09.png

    Answer:
        (Write your answer here.)
    """
    img_in = load_image(file_apples)
    channel_r, channel_g, channel_b = _rgb_channels(img_in)
    show_images(
        [img_in, None, None, channel_r, channel_g, channel_b],
        ["Orig", "", "", "R", "G", "B"],
        3,
        2,
    )

    image_r = img_in.copy()
    image_g = img_in.copy()
    image_b = img_in.copy()
    image_r[:, :, (1, 2)] = 0
    image_g[:, :, (0, 2)] = 0
    image_b[:, :, (0, 1)] = 0
    show_images(
        [img_in, None, None, image_r, image_g, image_b],
        ["Orig", "", "", "R", "G", "B"],
        3,
        2,
    )


def do_test10():
    """HSV color model.

    Exercise P03.10
    TODO:
        What happens in the hue channel (H) on the red apple? Why?
        Hint: hue is an angle.
        Save the best image to outs/exercise_03/fig_test10.png

    Answer:
        (Write your answer here.)
    """
    img_in = load_image(file_apples)
    img_hsv = skimage.color.rgb2hsv(img_in)
    show_images(
        [img_in, None, None, img_hsv[:, :, 0], img_hsv[:, :, 1], img_hsv[:, :, 2]],
        ["Orig", "", "", "H", "S", "V"],
        3,
        2,
    )


def do_test11():
    """CIELab color model.

    Exercise P03.11
    TODO:
        Explain what appears in the L, a and b channels and why.
        Save the best image to outs/exercise_03/fig_test11.png

    Answer:
        (Write your answer here.)
    """
    img_in = load_image(file_apples)
    img_lab = skimage.color.rgb2lab(img_in)
    show_images(
        [img_in, None, None, img_lab[:, :, 0], img_lab[:, :, 1], img_lab[:, :, 2]],
        ["Orig", "", "", "L", "a", "b"],
        3,
        2,
        rescale_colors=False,
    )


def do_test12():
    """Segmenting the apple with thresholds in Lab.

    Exercise P03.12
    TODO:
        Tune the threshold values to segment the red apple.
        Pay attention to the use of logical operations when combining several thresholds.
        Save the best image to outs/exercise_03/fig_test12.png

    Answer:
        (State the chosen thresholds and justify them.)
    """
    img_in = load_image(file_apples)
    img_lab = skimage.color.rgb2lab(img_in)
    channel_l, channel_a, channel_b = img_lab[:, :, 0], img_lab[:, :, 1], img_lab[:, :, 2]

    th_l_max, th_l_min = 100, 0
    th_a_max, th_a_min = 0, -70
    th_b_max, th_b_min = 70, -70

    seg_l = np.logical_and(channel_l < th_l_max, channel_l > th_l_min)
    seg_a = np.logical_and(channel_a < th_a_max, channel_a > th_a_min)
    seg_b = np.logical_and(channel_b < th_b_max, channel_b > th_b_min)
    segmented_image = np.logical_and(np.logical_and(seg_a, seg_b), seg_l)
    show_images(
        [img_in, None, segmented_image, channel_l, channel_a, channel_b],
        ["Orig", "", "Segmented", "L", "a", "b"],
        3,
        2,
        rescale_colors=False,
    )
    show_image(segmented_image, "Apple mask")


def do_test13():
    """Segmenting a fruit in the still-life image.

    Exercise P03.13
    TODO:
        Using the still-life image (file_still_life), pick a fruit and segment it in at
        least two color models. Which color model gives the best segmentation? Why?
        Save the image to outs/exercise_03/fig_test13_XXX.png

    Answer:
        (Write your answer here.)
    """


TESTS = {f.__name__: f for f in (do_test09, do_test10, do_test11, do_test12, do_test13)}

if __name__ == "__main__":
    run(TESTS, defaults=["do_test09"])
    wait_for_user()
