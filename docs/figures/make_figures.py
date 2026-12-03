"""Genera las figuras de docs/figures/ que se pueden reproducir con código.

Sustituyen a figuras del cuaderno antiguo (las basadas en imágenes de terceros)
por versiones hechas con imágenes libres de ``skimage.data`` o de ``data/``.

Uso (desde la raíz del repositorio):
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


def guardar(fig, nombre: str) -> None:
    destino_png = FIG_DIR / f"{nombre}.png"
    fig.savefig(destino_png, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    # WebP mucho más ligero que PNG
    from PIL import Image

    Image.open(destino_png).convert("RGB").save(FIG_DIR / f"{nombre}.webp", quality=80, method=6)
    destino_png.unlink()
    print("generada:", FIG_DIR / f"{nombre}.webp")


def gris_vs_color() -> None:
    """Imagen en gris (1 canal) vs imagen en color (3 canales), con zoom a los píxeles."""
    rgb = skimage.data.astronaut()
    gris = skimage.color.rgb2gray(rgb)
    zoom = (slice(100, 116), slice(180, 196))
    fig, ax = plt.subplots(2, 2, figsize=(7, 7))
    ax[0, 0].imshow(gris, cmap="gray")
    ax[0, 0].set_title("Gris: M x N (1 canal)")
    ax[0, 1].imshow(rgb)
    ax[0, 1].set_title("Color: M x N x 3 (R, G, B)")
    ax[1, 0].imshow(gris[zoom], cmap="gray", vmin=0, vmax=1)
    ax[1, 0].set_title("Zoom: cada celda es un píxel")
    ax[1, 1].imshow(rgb[zoom])
    ax[1, 1].set_title("Zoom: cada píxel tiene 3 valores")
    for a in ax.ravel():
        a.set_xticks([])
        a.set_yticks([])
    guardar(fig, "02_gris_vs_color")


def coordenadas_imagen() -> None:
    """Una imagen es una matriz: f(i, j) con i = fila, j = columna."""
    img = (skimage.data.camera()[::64, ::64]).astype(int)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    for (i, j), v in np.ndenumerate(img):
        ax.text(j, i, str(v), ha="center", va="center", fontsize=7, color="red")
    ax.set_xlabel("j (columnas)")
    ax.set_ylabel("i (filas)")
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    ax.set_title(f"f(i, j): imagen de {img.shape[0]} x {img.shape[1]} píxeles", pad=30)
    guardar(fig, "02_coordenadas_imagen")


def realce() -> None:
    """Realce por máscara de desenfoque: I + k (I - G * I)."""
    img = skimage.data.camera() / 255.0
    suave = skimage.filters.gaussian(img, sigma=2)
    detalle = img - suave
    afilada = np.clip(img + 1.5 * detalle, 0, 1)
    fig, ax = plt.subplots(1, 4, figsize=(12, 3.4))
    for a, im, titulo in zip(
        ax,
        (img, suave, detalle, afilada),
        ("original I", "suavizada G*I", "detalle I - G*I", "afilada I + k(I - G*I)"),
        strict=True,
    ):
        a.imshow(im, cmap="gray")
        a.set_title(titulo)
        a.set_axis_off()
    guardar(fig, "04_realce")


def esquema_cnn() -> None:
    """Esquema de la CNN de la práctica 8 generado con matplotlib."""
    capas = [
        ("Entrada\n3x32x32", "#d9d9d9"),
        ("Conv 3x3\n32 + ReLU", "#f4b183"),
        ("MaxPool\n2x2", "#9dc3e6"),
        ("Conv 3x3\n64 + ReLU", "#f4b183"),
        ("MaxPool\n2x2", "#9dc3e6"),
        ("Conv 3x3\n64 + ReLU", "#f4b183"),
        ("Flatten\n1024", "#d9d9d9"),
        ("Densa\n64 + ReLU", "#a9d18e"),
        ("Densa\n10 (logits)", "#a9d18e"),
        ("Softmax\n(inferencia)", "#ff9999"),
    ]
    fig, ax = plt.subplots(figsize=(12, 2.2))
    for k, (texto, color) in enumerate(capas):
        ax.add_patch(plt.Rectangle((k * 1.2, 0), 1, 1, color=color, ec="k"))
        ax.text(k * 1.2 + 0.5, 0.5, texto, ha="center", va="center", fontsize=8)
        if k:
            ax.annotate("", (k * 1.2, 0.5), (k * 1.2 - 0.2, 0.5), arrowprops={"arrowstyle": "->"})
    ax.set_xlim(-0.1, len(capas) * 1.2)
    ax.set_ylim(-0.1, 1.1)
    ax.set_axis_off()
    guardar(fig, "08_cnn_simple")


if __name__ == "__main__":
    gris_vs_color()
    coordenadas_imagen()
    realce()
    esquema_cnn()
