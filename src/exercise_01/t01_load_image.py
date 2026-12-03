"""Practice 1 · Loading, displaying and saving images (t01_load_image.py).

The tools to load, save and display images live in ``src/utils`` and are used
throughout all the practices. This script re-exports them (so that
``from src.exercise_01.t01_load_image import show_image`` keeps working)
and shows an example of how to use them.

How to run it:
    uv run python -m src.exercise_01.t01_load_image

Exercise P01.02
TODO:
    Understand this code and make it work, making sure you have selected the right
    interpreter (``.venv``). Open ``src/utils/io.py`` and ``src/utils/viz.py`` and find
    the functions used here.

Answer:
    (Explain what each function does and what the RGB value of a pixel is.)
"""

from src.utils import (
    data_path,
    load_image,
    output_dir,
    save_image,
    show_image,
    show_images,
)

__all__ = ["load_image", "save_image", "show_image", "show_images"]

ROW, COLUMN = 30, 50  # Example pixel (row=30, column=50), as in task P1


def main() -> None:
    output_folder = output_dir(__file__)
    image_rgb = load_image(data_path("underwater", "Ancuti01.png"))
    r, g, b = image_rgb[ROW, COLUMN, :3]
    print(f"Image size: {image_rgb.shape}, dtype: {image_rgb.dtype}")
    print(f"RGB value of pixel ({ROW}, {COLUMN}): {r}, {g}, {b}")
    show_image(
        image_rgb,
        title=f"Example: RGB of pixel ({ROW},{COLUMN}) = {r},{g},{b}",
        save_figure=True,
        figure_save_path=output_folder / "t01_load_image_example.png",
    )


# It is good practice to use this if so that no code runs when the script is imported.
if __name__ == "__main__":
    main()
