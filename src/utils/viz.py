"""Visualización de imágenes con matplotlib.

No se fija ningún backend: matplotlib elige el adecuado (ventana en VS Code / escritorio,
``Agg`` en servidores o tests). Para ejecutar sin ventanas: ``MPLBACKEND=Agg``.
"""

import math
from collections.abc import Sequence
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

DPI = 150


def es_interactivo() -> bool:
    """``True`` si matplotlib puede abrir ventanas."""
    backend = matplotlib.get_backend().lower()
    return not any(b in backend for b in ("agg", "pdf", "svg", "ps", "cairo", "template"))


def mostrar(block: bool = True) -> None:
    """Muestra las figuras abiertas si hay pantalla; si no, las cierra."""
    if es_interactivo():
        plt.show(block=block)
    else:
        plt.close("all")


def _pintar(ax, imagen, titulo: str, rescale_colors: bool) -> None:
    if imagen is None:
        ax.set_axis_off()
        return
    imagen = np.asarray(imagen)
    if imagen.ndim == 2:
        if rescale_colors and imagen.dtype != bool:
            vmax = 255 if imagen.max() > 1.0 else 1
            ax.imshow(imagen, cmap="gray", vmin=0, vmax=vmax)
        else:
            ax.imshow(imagen, cmap="gray")
    else:
        if np.issubdtype(imagen.dtype, np.floating) and imagen.max() > 1.0:
            # Imagen float fuera de [0, 1] (p. ej. suma de imágenes): se normaliza para verla.
            imagen = (imagen - imagen.min()) / (imagen.max() - imagen.min() + 1e-12)
        ax.imshow(imagen)
    ax.set_title(titulo)


def _guardar(fig, figure_save_path) -> None:
    path = Path(figure_save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    print(f"Figura guardada en: {path}")


def visualizar_imagen(
    imagen,
    titulo: str = "nombre_del_estudiante",
    block: bool = True,
    save_figure: bool = False,
    figure_save_path: str | Path | None = None,
    rescale_colors: bool = True,
):
    """Visualiza una imagen y, si se indica, guarda la figura.

    :param imagen: imagen RGB (M x N x 3) o en gris (M x N).
    :param titulo: título de la figura (incluye tu nombre o grupo cuando se pida).
    :param block: si ``True`` el programa se detiene hasta cerrar la ventana.
    :param save_figure: si ``True`` guarda la figura en ``figure_save_path``.
    :param rescale_colors: en imágenes de gris fija la escala 0-1 o 0-255.
    """
    fig, ax = plt.subplots(1, 1)
    _pintar(ax, imagen, titulo, rescale_colors)
    if save_figure:
        if figure_save_path is None:
            raise ValueError("Indica figure_save_path para guardar la figura")
        _guardar(fig, figure_save_path)
    mostrar(block=block)
    return fig


def visualizar_imagenes(
    lista_imagen: Sequence,
    lista_titulos: Sequence[str],
    n_row: int,
    n_col: int = 1,
    block: bool = True,
    save_figure: bool = False,
    figure_save_path: str | Path | None = None,
    rescale_colors: bool = True,
):
    """Visualiza varias imágenes en una rejilla ``n_row x n_col`` (rellenada por columnas).

    Usa ``None`` en ``lista_imagen`` para dejar un hueco vacío.
    """
    if len(lista_imagen) != len(lista_titulos):
        raise ValueError("lista_imagen y lista_titulos deben tener la misma longitud")
    if n_row < 1 or n_col < 1:
        raise ValueError("n_row y n_col deben ser >= 1")
    if len(lista_imagen) > n_row * n_col:
        n_col = math.ceil(len(lista_imagen) / n_row)

    fig, axes = plt.subplots(n_row, n_col, squeeze=False, sharex=True, sharey=True)
    for ax in axes.ravel():
        ax.set_axis_off()
    for i, (imagen, titulo) in enumerate(zip(lista_imagen, lista_titulos, strict=True)):
        ax = axes[i % n_row, i // n_row]
        ax.set_axis_on()
        _pintar(ax, imagen, titulo, rescale_colors)

    if save_figure:
        if figure_save_path is None:
            raise ValueError("Indica figure_save_path para guardar la figura")
        _guardar(fig, figure_save_path)
    mostrar(block=block)
    return fig
