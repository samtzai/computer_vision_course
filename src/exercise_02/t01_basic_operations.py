"""Practice 2 · Basic image operations (t01_basic_operations.py).

Group: ________    Members: ________________________________

Data types, color channels, slicing / ROIs, image arithmetic and masks.
The theory is in ``src/exercise_02/readme_exercise.md``.

How to run it:
    uv run python -m src.exercise_02.t01_basic_operations --list
    uv run python -m src.exercise_02.t01_basic_operations --test do_test04
    uv run python -m src.exercise_02.t01_basic_operations --test all

Answer each question in the ``Answer:`` block of its function.
Figures are saved to ``outs/exercise_02/``.
"""

import numpy as np
import skimage.color

from src.utils import data_path, load_image, output_dir, show_image
from src.utils.cli import run, wait_for_user

# TODO: choose a color image for exercises 03, 04 and 05 (e.g. "color/flor.jpg")
STUDENT_CHOSEN_FILE = "color/paisaje_01.jpg"

file_img_01 = data_path("underwater", "Ancuti01.png")
file_img_02 = data_path("underwater", "Ancuti03.png")
file_logo = data_path("mascaras", "logo_ehu.png")
file_base = data_path("mascaras", "orto.jpg")

output_folder = output_dir(__file__)


def chosen_image() -> np.ndarray:
    return load_image(data_path(*STUDENT_CHOSEN_FILE.split("/")))


def do_test01():
    """Dimensions, size and data type of an image.

    Exercise P02.01
    TODO:
        Comment on what the code does. What do shape, size and dtype mean?

    Answer:
        (Write your answer here.)
    """
    img_in = load_image(file_img_01)
    print("Dimensions: " + str(img_in.shape))
    print("Size (number of pixels x channels): " + str(img_in.size))
    print("Data type: " + str(img_in.dtype))

    # copy the image
    img_out = img_in.copy()
    print("Dimensions: " + str(img_out.shape))
    print("Size (number of pixels x channels): " + str(img_out.size))
    print("Data type: " + str(img_out.dtype))


def do_test02():
    """Loop that loads and displays images.

    Exercise P02.02
    TODO:
        Comment on what the code does.

    Answer:
        (Write your answer here.)
    """
    for i in range(1, 11):
        file_img = data_path("underwater", f"Ancuti{i:02d}.png")
        print("Image: " + str(file_img))
        img_in = load_image(file_img)
        show_image(img_in, f"image number {i}", block=True)


def do_test03():
    """Color to grayscale conversion.

    Exercise P02.03
    TODO:
        On the color image of your choice (STUDENT_CHOSEN_FILE):
        - What is the size of img_in and img_out? And their data type?
        - Modify the function so that the title shows the image size
          (height, width, number of channels) and save the figures to outs/exercise_02/.

    Answer:
        (Write your answer here.)
    """
    img_in = load_image(file_img_01)
    img_out = skimage.color.rgb2gray(img_in)

    show_image(
        img_in,
        title="original image",
        save_figure=True,
        figure_save_path=output_folder / "fig_test03_in.png",
    )
    show_image(
        img_out,
        title="grayscale image",
        save_figure=True,
        figure_save_path=output_folder / "fig_test03_out.png",
    )


def do_test04():
    """Splitting the R, G and B channels.

    Exercise P02.04
    TODO:
        On the color image of your choice:
        - Pick one of the three channels of img_in and set it to zero using slicing
          (slicing can also be used for assignment).
        - Display and comment on the result. Save the resulting figure.

    Answer:
        (Write your answer here.)
    """
    img_in = load_image(file_img_01)

    show_image(
        img_in,
        title="original image",
        save_figure=True,
        figure_save_path=output_folder / "fig_test04_in.png",
    )

    # skimage loads images in R, G, B order
    channel_r = img_in[:, :, 0]
    channel_g = img_in[:, :, 1]
    channel_b = img_in[:, :, 2]

    for channel, name in ((channel_r, "r"), (channel_g, "g"), (channel_b, "b")):
        show_image(
            channel,
            title=f"channel {name}",
            save_figure=True,
            figure_save_path=output_folder / f"fig_test04_{name}.png",
        )

    # TODO: img_in_one_channel_zeroed = ...
    # show_image(img_in_one_channel_zeroed, title="image with one channel removed",
    #            save_figure=True,
    #            figure_save_path=output_folder / "fig_test04_channel_removed.png")


def do_test05():
    """Regions of interest (ROI) with slicing.

    Exercise P02.05
    TODO:
        Repeat the code on the color image of your choice and save the figure.
        What does the code do? What do the indices [15:350, 180:480, :] represent?

    Answer:
        (Write your answer here.)
    """
    img_in = load_image(file_img_01)
    img_roi = img_in[15:350, 180:480, :]
    show_image(
        img_roi,
        title="ROI image",
        save_figure=True,
        figure_save_path=output_folder / "fig_test05_roi.png",
    )


def do_test06():
    """Replacing an ROI with its grayscale version.

    Exercise P02.06
    TODO:
        What does the code do?

    Answer:
        (Write your answer here.)
    """
    img_in = load_image(file_img_01)
    show_image(img_in, title="original image")
    img_roi = img_in[15:350, 180:480, :]
    img_roi_gray = np.average(img_roi, axis=2)  # gray level as the mean of R, G and B

    img_out = img_in.copy()
    img_out[15:350, 180:480, 0] = img_roi_gray
    img_out[15:350, 180:480, 1] = img_roi_gray
    img_out[15:350, 180:480, 2] = img_roi_gray

    show_image(
        img_out,
        title="reconstructed image",
        save_figure=True,
        figure_save_path=output_folder / "fig_test06_recon.png",
    )


def do_test07():
    """Copying a region of an image to another position.

    Exercise P02.07
    TODO:
        Based on the previous example, replace the statue with the diver.
        Save the figure to outs/exercise_02/fig_test07_recon.png.

    Answer:
        (Explain how you located the coordinates and how you made the copy.)
    """
    img_in = load_image(file_img_01)
    show_image(img_in, title="original image")

    # TODO: your code here
    # show_image(img_out, title="reconstructed image", save_figure=True,
    #            figure_save_path=output_folder / "fig_test07_recon.png")


def do_test08():
    """Image arithmetic: addition, subtraction, absolute value and blending.

    Exercise P02.08
    TODO:
        Review the code and analyze the results:
        - What is the data type of the image?
        - What is the maximum value img_sum can reach? What happens when it saturates?
        - What happens if you convert the images to real numbers (commented lines) and repeat?

    Answer:
        (Write your answer here.)
    """
    img_in1 = load_image(file_img_01)
    img_in2 = load_image(file_img_02)

    # img_in1 = load_image(file_img_01).astype(float) / 255.0
    # img_in2 = load_image(file_img_02).astype(float) / 255.0

    show_image(img_in1, title="image 1")
    show_image(img_in2, title="image 2")

    img_sum = img_in1 + img_in2
    show_image(
        img_sum,
        title="sum image",
        save_figure=True,
        figure_save_path=output_folder / "fig_test08_sum.png",
    )

    img_diff = img_in1 - img_in2
    show_image(
        img_diff,
        title="difference image",
        save_figure=True,
        figure_save_path=output_folder / "fig_test08_diff.png",
    )

    img_diff_abs = np.abs(img_in1 - img_in2)
    show_image(
        img_diff_abs,
        title="absolute difference image",
        save_figure=True,
        figure_save_path=output_folder / "fig_test08_diff_abs.png",
    )

    img_blending = 0.30 * img_in1 + 0.70 * img_in2
    show_image(
        img_blending / 255.0,
        title="blended image",
        save_figure=True,
        figure_save_path=output_folder / "fig_test08_blending.png",
    )


def do_test09():
    """Logical operations and masks: pasting the UPV/EHU logo onto an orthophoto.

    Exercise P02.09
    TODO:
        Review the code and analyze the results. Pay attention to the mask:
        you will need it for the Sesame Street task (t02_template.py).
        How does the threshold value affect the result?
        Save the final figure to outs/exercise_02/fig_test09_mask.png.

    Answer:
        (Write your answer here.)
    """
    img_logo = load_image(file_logo)
    img_base = load_image(file_base)
    show_image(img_base, title="base image")
    show_image(img_logo, title="logo image")

    # Select the area of the image where the logo will go
    rows, cols, _ = img_logo.shape
    roi = img_base[0:rows, 0:cols, :]

    # Note: rgb2gray converts the image to float and rescales it from zero to one
    img_logo_gray = skimage.color.rgb2gray(img_logo)

    # Mask of the logo information
    threshold = 0.2
    mask = img_logo_gray > threshold
    show_image(mask, title="logo mask")

    mask_inv = np.logical_not(mask)
    show_image(mask_inv, title="inverted mask")

    # Three-channel masks so that they can be multiplied with RGB images
    mask_inv = np.stack((mask_inv, mask_inv, mask_inv), axis=-1)
    mask = np.stack((mask, mask, mask), axis=-1)

    # Set to 0 the part of the logo we are not interested in
    img_logo_clean = mask * img_logo
    show_image(img_logo_clean, title="clean logo")

    # Set to 0 the area of the base image where the logo will go
    img_roi_clean = mask_inv * roi
    show_image(img_roi_clean, title="clean base ROI")

    dst = img_roi_clean + img_logo_clean
    show_image(dst, title="sum")

    img_base[0:rows, 0:cols] = dst
    show_image(
        img_base,
        title="logo on the orthophoto",
        save_figure=True,
        figure_save_path=output_folder / "fig_test09_mask.png",
    )


TESTS = {
    f.__name__: f
    for f in (
        do_test01,
        do_test02,
        do_test03,
        do_test04,
        do_test05,
        do_test06,
        do_test07,
        do_test08,
        do_test09,
    )
}

if __name__ == "__main__":
    run(TESTS, defaults=["do_test01"])
    wait_for_user()
