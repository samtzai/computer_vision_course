"""Generate the figures in docs/figures/ that can be reproduced with code.

They replace figures from the former lab notebook (those based on third-party images)
with versions built from free images in ``skimage.data`` or ``data/``.

Usage (from the repository root):
    uv run python docs/figures/make_figures.py
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import skimage.color  # noqa: E402
import skimage.data  # noqa: E402
import skimage.filters  # noqa: E402

FIG_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(FIG_DIR.parents[1]))
DPI = 110


def save(fig, name: str) -> None:
    target_png = FIG_DIR / f"{name}.png"
    fig.savefig(target_png, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    # WebP is much lighter than PNG
    from PIL import Image

    Image.open(target_png).convert("RGB").save(FIG_DIR / f"{name}.webp", quality=80, method=6)
    target_png.unlink()
    print("generated:", FIG_DIR / f"{name}.webp")


def gray_vs_color() -> None:
    """Grayscale image (1 channel) vs color image (3 channels), with a zoom on the pixels."""
    rgb = skimage.data.astronaut()
    gray = skimage.color.rgb2gray(rgb)
    zoom = (slice(100, 116), slice(180, 196))
    fig, ax = plt.subplots(2, 2, figsize=(7, 7))
    ax[0, 0].imshow(gray, cmap="gray")
    ax[0, 0].set_title("Grayscale: M x N (1 channel)")
    ax[0, 1].imshow(rgb)
    ax[0, 1].set_title("Color: M x N x 3 (R, G, B)")
    ax[1, 0].imshow(gray[zoom], cmap="gray", vmin=0, vmax=1)
    ax[1, 0].set_title("Zoom: each cell is a pixel")
    ax[1, 1].imshow(rgb[zoom])
    ax[1, 1].set_title("Zoom: each pixel has 3 values")
    for a in ax.ravel():
        a.set_xticks([])
        a.set_yticks([])
    save(fig, "02_gris_vs_color")


def image_coordinates() -> None:
    """An image is a matrix: f(i, j) with i = row, j = column."""
    img = (skimage.data.camera()[::64, ::64]).astype(int)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    for (i, j), v in np.ndenumerate(img):
        ax.text(j, i, str(v), ha="center", va="center", fontsize=7, color="red")
    ax.set_xlabel("j (columns)")
    ax.set_ylabel("i (rows)")
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    ax.set_title(f"f(i, j): {img.shape[0]} x {img.shape[1]} pixel image", pad=30)
    save(fig, "02_coordenadas_imagen")


def sharpening() -> None:
    """Unsharp masking: I + k (I - G * I)."""
    img = skimage.data.camera() / 255.0
    smooth = skimage.filters.gaussian(img, sigma=2)
    detail = img - smooth
    sharpened = np.clip(img + 1.5 * detail, 0, 1)
    fig, ax = plt.subplots(1, 4, figsize=(12, 3.4))
    for a, im, title in zip(
        ax,
        (img, smooth, detail, sharpened),
        ("original I", "smoothed G*I", "detail I - G*I", "sharpened I + k(I - G*I)"),
        strict=True,
    ):
        a.imshow(im, cmap="gray")
        a.set_title(title)
        a.set_axis_off()
    save(fig, "04_realce")


def cnn_diagram() -> None:
    """Diagram of the practice 8 CNN, drawn with matplotlib."""
    layers = [
        ("Input\n3x32x32", "#d9d9d9"),
        ("Conv 3x3\n32 + ReLU", "#f4b183"),
        ("MaxPool\n2x2", "#9dc3e6"),
        ("Conv 3x3\n64 + ReLU", "#f4b183"),
        ("MaxPool\n2x2", "#9dc3e6"),
        ("Conv 3x3\n64 + ReLU", "#f4b183"),
        ("Flatten\n1024", "#d9d9d9"),
        ("Dense\n64 + ReLU", "#a9d18e"),
        ("Dense\n10 (logits)", "#a9d18e"),
        ("Softmax\n(inference)", "#ff9999"),
    ]
    fig, ax = plt.subplots(figsize=(12, 2.2))
    for k, (text, color) in enumerate(layers):
        ax.add_patch(plt.Rectangle((k * 1.2, 0), 1, 1, color=color, ec="k"))
        ax.text(k * 1.2 + 0.5, 0.5, text, ha="center", va="center", fontsize=8)
        if k:
            ax.annotate("", (k * 1.2, 0.5), (k * 1.2 - 0.2, 0.5), arrowprops={"arrowstyle": "->"})
    ax.set_xlim(-0.1, len(layers) * 1.2)
    ax.set_ylim(-0.1, 1.1)
    ax.set_axis_off()
    save(fig, "08_cnn_simple")


if __name__ == "__main__":
    gray_vs_color()
    image_coordinates()
    sharpening()
    cnn_diagram()
