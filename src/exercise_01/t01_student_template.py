"""Practice 1 · Student template (t01_student_template.py).

Group: ________    Members: ________________________________

How to run it:
    uv run python -m src.exercise_01.t01_student_template

Exercise P01.03
TODO:
    Modify this script so that it:
      1. Loads any other image from ``data/`` (or one of your own, copied into ``data/``).
      2. Prints the value of the pixel at row=30, column=50.
      3. Displays the image with your name (or group) and the pixel value in the title.
      4. Saves the figure to ``outs/exercise_01/test_figure.png``.
    Then commit and push ``src/`` and ``outs/`` to your repository.

Answer:
    (Explain which image you chose, the value of pixel (30, 50) and what it means.)
"""

from src.utils import data_path, load_image, output_dir, show_image

ROW, COLUMN = 30, 50
STUDENT_NAME = "Name Surname"  # TODO: write your name or group here


def main() -> None:
    output_folder = output_dir(__file__)

    # TODO: replace the image with a different one
    image_rgb = load_image(data_path("underwater", "Ancuti01.png"))

    # TODO: read and print the value of pixel (ROW, COLUMN)
    pixel_value = None

    show_image(
        image_rgb,
        title=f"{STUDENT_NAME} - pixel ({ROW},{COLUMN}) = {pixel_value}",
        save_figure=True,
        figure_save_path=output_folder / "test_figure.png",
    )


if __name__ == "__main__":
    main()
