"""Image visualization with matplotlib.

No backend is forced: matplotlib picks the right one (a window in VS Code / on a desktop,
``Agg`` on servers or in tests). To run without windows: ``MPLBACKEND=Agg``.
"""

import math
from collections.abc import Sequence
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

DPI = 150


def is_interactive() -> bool:
    """``True`` if matplotlib can open windows."""
    backend = matplotlib.get_backend().lower()
    return not any(b in backend for b in ("agg", "pdf", "svg", "ps", "cairo", "template"))


def show(block: bool = True) -> None:
    """Show the open figures if there is a display; otherwise close them."""
    if is_interactive():
        plt.show(block=block)
    else:
        plt.close("all")


def _draw(ax, image, title: str, rescale_colors: bool) -> None:
    if image is None:
        ax.set_axis_off()
        return
    image = np.asarray(image)
    if image.ndim == 2:
        if rescale_colors and image.dtype != bool:
            vmax = 255 if image.max() > 1.0 else 1
            ax.imshow(image, cmap="gray", vmin=0, vmax=vmax)
        else:
            ax.imshow(image, cmap="gray")
    else:
        if np.issubdtype(image.dtype, np.floating) and image.max() > 1.0:
            # Float image outside [0, 1] (e.g. a sum of images): normalize it for display.
            image = (image - image.min()) / (image.max() - image.min() + 1e-12)
        ax.imshow(image)
    ax.set_title(title)


def _save(fig, figure_save_path) -> None:
    path = Path(figure_save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    print(f"Figure saved to: {path}")


def show_image(
    image,
    title: str = "student_name",
    block: bool = True,
    save_figure: bool = False,
    figure_save_path: str | Path | None = None,
    rescale_colors: bool = True,
):
    """Display an image and, optionally, save the figure.

    :param image: RGB (M x N x 3) or grayscale (M x N) image.
    :param title: figure title (include your name or group when requested).
    :param block: if ``True``, the program waits until the window is closed.
    :param save_figure: if ``True``, save the figure to ``figure_save_path``.
    :param rescale_colors: for grayscale images, fix the scale to 0-1 or 0-255.
    """
    fig, ax = plt.subplots(1, 1)
    _draw(ax, image, title, rescale_colors)
    if save_figure:
        if figure_save_path is None:
            raise ValueError("Provide figure_save_path to save the figure")
        _save(fig, figure_save_path)
    show(block=block)
    return fig


def show_images(
    images: Sequence,
    titles: Sequence[str],
    n_row: int,
    n_col: int = 1,
    block: bool = True,
    save_figure: bool = False,
    figure_save_path: str | Path | None = None,
    rescale_colors: bool = True,
):
    """Display several images on an ``n_row x n_col`` grid (filled column by column).

    Use ``None`` in ``images`` to leave an empty slot.
    """
    if len(images) != len(titles):
        raise ValueError("images and titles must have the same length")
    if n_row < 1 or n_col < 1:
        raise ValueError("n_row and n_col must be >= 1")
    if len(images) > n_row * n_col:
        n_col = math.ceil(len(images) / n_row)

    fig, axes = plt.subplots(n_row, n_col, squeeze=False, sharex=True, sharey=True)
    for ax in axes.ravel():
        ax.set_axis_off()
    for i, (image, title) in enumerate(zip(images, titles, strict=True)):
        ax = axes[i % n_row, i // n_row]
        ax.set_axis_on()
        _draw(ax, image, title, rescale_colors)

    if save_figure:
        if figure_save_path is None:
            raise ValueError("Provide figure_save_path to save the figure")
        _save(fig, figure_save_path)
    show(block=block)
    return fig
