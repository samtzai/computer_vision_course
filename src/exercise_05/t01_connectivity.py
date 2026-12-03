"""Practice 5 · Connectivity and labeling of binary images (t01_connectivity.py).

Group: ________    Members: ________________________________

Connected-component labeling (``label``), property measurement (``regionprops``)
and quality control of rice grains and chickpeas.

How to run it:
    uv run python -m src.exercise_05.t01_connectivity --list
    uv run python -m src.exercise_05.t01_connectivity --test do_test_image_connectivity_coins

Answer each question in its ``Answer:`` block.
Figures are saved to ``outs/exercise_05/``.
"""

import math

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from skimage import data
from skimage.color import label2rgb
from skimage.draw import ellipse
from skimage.filters import threshold_otsu
from skimage.measure import label, regionprops
from skimage.morphology import closing, dilation, disk, erosion, footprint_rectangle, opening
from skimage.segmentation import clear_border
from skimage.transform import rotate

from src.utils import data_path, load_image, output_dir, show_image
from src.utils.cli import run, wait_for_user
from src.utils.viz import show

file_rice = data_path("conectividad", "rice.png")
file_chickpeas = data_path("conectividad", "garbanzos.bmp")

output_folder = output_dir(__file__)


def do_test_image_connectivity_coins():
    """Labeling coins with label and regionprops.

    Exercise P05.01
    TODO:
        Look at the code and at how the label and regionprops functions are used; you will
        use them in the following exercises. What does clear_border do? Why do we filter
        by area?

    Answer:
        (Write your answer here.)
    """
    image = data.coins()[50:-50, 50:-50]
    thresh = threshold_otsu(image)
    bw = closing(image > thresh, footprint_rectangle((3, 3)))

    # remove the objects touching the image border
    cleared = clear_border(bw)

    label_image = label(cleared)
    image_label_overlay = label2rgb(label_image, image=image)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.imshow(image_label_overlay)

    for region in regionprops(label_image):
        # keep only regions that are large enough
        if region.area >= 100:
            minr, minc, maxr, maxc = region.bbox
            rect = mpatches.Rectangle(
                (minc, minr), maxc - minc, maxr - minr, fill=False, edgecolor="red", linewidth=2
            )
            ax.add_patch(rect)

    ax.set_axis_off()
    plt.tight_layout()
    fig.savefig(output_folder / "fig_connectivity_coins.png", dpi=150)
    show()


def do_test_image_connectivity_ellipse():
    """Centroid, orientation, axes and bounding box of an ellipse.

    Exercise P05.02
    TODO:
        Look at how centroid, orientation, axis_major_length, axis_minor_length and bbox
        are used. You will use them in the following exercises.

    Answer:
        (Write your answer here.)
    """
    image = np.zeros((600, 600))
    rr, cc = ellipse(300, 350, 100, 220)
    image[rr, cc] = 1
    image = rotate(image, angle=15, order=0)

    label_img = label(image)
    regions = regionprops(label_img)

    fig, ax = plt.subplots()
    ax.imshow(image, cmap="gray")

    for props in regions:
        y0, x0 = props.centroid
        orientation = props.orientation
        x1 = x0 + math.cos(orientation) * 0.5 * props.axis_minor_length
        y1 = y0 - math.sin(orientation) * 0.5 * props.axis_minor_length
        x2 = x0 - math.sin(orientation) * 0.5 * props.axis_major_length
        y2 = y0 - math.cos(orientation) * 0.5 * props.axis_major_length

        ax.plot((x0, x1), (y0, y1), "-r", linewidth=2.5)
        ax.plot((x0, x2), (y0, y2), "-r", linewidth=2.5)
        ax.plot(x0, y0, ".g", markersize=15)

        minr, minc, maxr, maxc = props.bbox
        bx = (minc, maxc, maxc, minc, minc)
        by = (minr, minr, maxr, maxr, minr)
        ax.plot(bx, by, "-b", linewidth=2.5)

    ax.axis((0, 600, 600, 0))
    fig.savefig(output_folder / "fig_connectivity_ellipse.png", dpi=150)
    show()


def do_test_image_rice_grains():
    """Quality control of rice grains.

    Exercise P05.03
    TODO:
        On the rice.png image:
        - Segment the image to isolate all the rice grains (note: the illumination is not
          uniform; remember the morphological correction from practice 4).
        - Using the labeling techniques studied, compute the area and the major length
          (major axis of the equivalent ellipse) of each grain.
        - Draw the bounding box of each analyzed object.
        - Imagine a quality control for a packaging machine: return the mean and the
          standard deviation of the length and the area of the grains.
        Save the figures to outs/exercise_05/image_rice_grains_XXX.png

    Answer:
        (Explain the process and report the values obtained.)
    """
    image = load_image(file_rice, as_gray=True)
    show_image(image, "rice.png")


def do_test_image_chickpeas():
    """Measuring chickpeas while removing the noodles (starter code).

    Exercise P05.04
    TODO:
        On the garbanzos.bmp image:
        - Segment the image to isolate the chickpeas and the noodles.
        - Using the labeling techniques studied, compute the area of each chickpea.
        - Draw the bounding box of each analyzed chickpea.
        - Return the mean and the standard deviation of the length and the area of the chickpeas.
        Note: the noodles must be removed at some point in the process.
        The code below is a starting point: understand it, comment it and improve it.
        Save the figures to outs/exercise_05/image_chickpeas_XXX.png

    Answer:
        (Explain the process and report the values obtained.)
    """
    image = load_image(file_chickpeas)
    image_b = image[:, :, 2]
    thresh = threshold_otsu(image_b)
    bw = image_b < thresh
    show_image(bw, "binary")
    # Fill holes
    bw = closing(bw, disk(5))
    # Remove the noodles (long, thin objects)
    bw = opening(bw, disk(25))
    show_image(bw, "without noodles")
    # Separate chickpeas that touch each other
    bw = erosion(bw, disk(25))
    show_image(bw, "separated chickpeas (eroded)")

    label_image = label(bw)
    # After erosion the chickpeas are smaller: we recover them by dilating each object
    # separately, so that they do not merge again.
    for i in range(1, label_image.max() + 1):
        bw_object_i = label_image == i
        bw_object_i_dilated = dilation(bw_object_i, disk(25))
        label_image[bw_object_i_dilated] = i

    image_label_overlay = label2rgb(label_image, image=image)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.imshow(image_label_overlay)
    areas = []
    for region in regionprops(label_image):
        if region.area >= 100:
            minr, minc, maxr, maxc = region.bbox
            rect = mpatches.Rectangle(
                (minc, minr), maxc - minc, maxr - minr, fill=False, edgecolor="red", linewidth=2
            )
            ax.add_patch(rect)
            if region.axis_major_length / region.axis_minor_length < 1.3:
                areas.append(region.area)

    if areas:
        print(f"Mean chickpea area: {np.mean(areas):.1f} pixels")
    ax.set_axis_off()
    plt.tight_layout()
    fig.savefig(output_folder / "image_chickpeas_example.png", dpi=150)
    show()


TESTS = {
    f.__name__: f
    for f in (
        do_test_image_connectivity_coins,
        do_test_image_connectivity_ellipse,
        do_test_image_rice_grains,
        do_test_image_chickpeas,
    )
}

if __name__ == "__main__":
    run(TESTS, defaults=["do_test_image_connectivity_coins"])
    wait_for_user()
