"""Practice 2 · Sesame Street task (t02_template.py).

Group: ________    Members: ________________________________

How to run it:
    uv run python -m src.exercise_02.t02_template

Answer each question in its ``Answer:`` block.
Figures are saved to ``outs/exercise_02/``.
"""

from src.utils import data_path, load_image, output_dir, show_image
from src.utils.cli import run

file_img_01 = data_path("color", "barrio_sesamo.jpg")
file_img_02 = data_path("color", "espinete.jpg")

output_folder = output_dir(__file__)


def integrate_espinete():
    """Color channels, slicing out faces and adding Espinete to the group photo.

    Exercise P02.10
    TODO:
        On the group image, extract the three color channels and plot them separately.
        Analyze the relationship between the grayscale image of each R, G and B channel
        and its color. Save the three channels (fig_espinete_r.png, fig_espinete_g.png,
        fig_espinete_b.png).

    Answer:
        (Write your answer here.)

    Exercise P02.11
    TODO:
        Set every channel but one to zero and plot the resulting image.
        Repeat with the three possible combinations (fig_espinete_r2.png, ...).

    Answer:
        (Write your answer here.)

    Exercise P02.12
    TODO:
        Using slicing, extract the faces of Coco (Grover), Epi (Ernie), Blas (Bert) and
        Triki (Cookie Monster) and display each face in a subplot (use show_images).
        Save the figure (fig_faces.png).

    Answer:
        (State the coordinates you used and how you obtained them.)

    Exercise P02.13
    TODO:
        Espinete is not in the group photo: add him using slicing and save the figure
        (fig_espinete_group.png).
        Bonus: paste him without his white background using a mask (as in do_test09):
          1. Compute the binary image with Espinete's pixels that are not white.
          2. Multiply this mask by Espinete's image.
          3. Add the result to the group image (with slicing), after zeroing that area.
        It can also be done with pixel-by-pixel for loops (slower).

    Answer:
        (Explain the algorithm you developed.)
    """
    img_group = load_image(file_img_01)
    img_espinete = load_image(file_img_02)

    show_image(img_group, title="group image")
    show_image(img_espinete, title="Espinete image")

    # P02.10 TODO
    # show_image(channel_r, title="???", save_figure=True,
    #            figure_save_path=output_folder / "fig_espinete_r.png")

    # P02.11 TODO
    # P02.12 TODO
    # P02.13 TODO


TESTS = {"integrate_espinete": integrate_espinete}

if __name__ == "__main__":
    run(TESTS)
