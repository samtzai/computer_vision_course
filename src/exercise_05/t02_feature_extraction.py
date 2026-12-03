"""Practice 5 · Geometric descriptor extraction (t02_feature_extraction.py).

Group: ________    Members: ________________________________

From a labeled binary image we extract, for each object, a descriptor vector
(area, extent, solidity, eccentricity) that we will use in practice 6.

How to run it:
    uv run python -m src.exercise_05.t02_feature_extraction

Answer each question in its ``Answer:`` block.
Figures are saved to ``outs/exercise_05/``.
"""

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pandas as pd
import skimage.color
from skimage.color import label2rgb
from skimage.measure import label, regionprops
from skimage.morphology import closing

from src.utils import data_path, load_image, output_dir, show_image
from src.utils.cli import run, wait_for_user
from src.utils.viz import show

file_shapes = data_path("color", "geometrias.png")

output_folder = output_dir(__file__)


def extract_descriptors(image_rgb):
    """Segment the shapes and return (label image, DataFrame of descriptors)."""
    image_gray = skimage.color.rgb2gray(image_rgb)
    image_binary = closing(image_gray > 0.1)
    label_image = label(image_binary)
    rows = [
        [r.label, r.area, r.extent, r.solidity, r.eccentricity]
        for r in regionprops(label_image)
        if r.area >= 10
    ]
    descriptors = pd.DataFrame.from_records(
        rows, columns=["Label", "Area", "Extent", "Solidity", "Eccentricity"], index="Label"
    )
    return label_image, descriptors


def do_test_image_shapes():
    """Geometric descriptors of the shapes.

    Exercise P05.05
    TODO:
        Run the script and analyze the list of descriptors. What does each one measure?
        Which ones can distinguish stars from circles and squares?

    Answer:
        (Write your answer here.)
    """
    image_rgb = load_image(file_shapes)
    show_image(image_rgb, "Original image")

    label_image, descriptors = extract_descriptors(image_rgb)
    image_label_overlay = label2rgb(label_image, image=image_rgb)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.imshow(image_label_overlay)
    for region in regionprops(label_image):
        if region.area >= 10:
            minr, minc, maxr, maxc = region.bbox
            rect = mpatches.Rectangle(
                (minc, minr), maxc - minc, maxr - minr, fill=False, edgecolor="red", linewidth=2
            )
            ax.add_patch(rect)
    ax.set_axis_off()
    plt.tight_layout()
    fig.savefig(output_folder / "fig_feature_extraction_shapes.png", dpi=150)
    show()

    # pandas is a library for handling tabular data
    print(descriptors)
    return descriptors


def do_test_image_shapes_2():
    """Classifying shapes with rules on the descriptors.

    Exercise P05.06
    TODO:
        Modify the previous exercise so that:
        - stars get a red bounding box,
        - circles and squares get a green bounding box.
        Save the figures to outs/exercise_05/fig_feature_extraction_XXX.png

    Answer:
        (Explain the method used and the chosen thresholds.)
    """


TESTS = {f.__name__: f for f in (do_test_image_shapes, do_test_image_shapes_2)}

if __name__ == "__main__":
    run(TESTS, defaults=["do_test_image_shapes"])
    wait_for_user()
