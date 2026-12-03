"""Práctica 1 · Cargar, visualizar y guardar imágenes (t01_load_image.py).

Las herramientas para cargar, guardar y visualizar imágenes viven en ``src/utils``
y se usan durante todas las prácticas. Este script las re-exporta (para que
``from src.exercise_01.t01_load_image import visualizar_imagen`` siga funcionando)
y muestra un ejemplo de uso.

Cómo ejecutarlo:
    uv run python -m src.exercise_01.t01_load_image

Ejercicio P01.02
TODO:
    Entiende este código y haz que funcione asegurándote de que tienes bien elegido el
    intérprete (``.venv``). Abre ``src/utils/io.py`` y ``src/utils/viz.py`` y localiza
    las funciones que se usan aquí.

Respuesta:
    (Explica qué hace cada función y qué es el valor RGB de un píxel.)
"""

from src.utils import (
    cargar_imagen,
    data_path,
    guardar_imagen,
    output_dir,
    visualizar_imagen,
    visualizar_imagenes,
)

__all__ = ["cargar_imagen", "guardar_imagen", "visualizar_imagen", "visualizar_imagenes"]

FILA, COLUMNA = 30, 50  # Píxel de ejemplo (fila=30, columna=50), igual que en la tarea P1


def main() -> None:
    output_folder = output_dir(__file__)
    imagen_rgb = cargar_imagen(data_path("underwater", "Ancuti01.png"))
    r, g, b = imagen_rgb[FILA, COLUMNA, :3]
    print(f"Tamaño de la imagen: {imagen_rgb.shape}, tipo: {imagen_rgb.dtype}")
    print(f"Valor RGB del píxel ({FILA}, {COLUMNA}): {r}, {g}, {b}")
    visualizar_imagen(
        imagen_rgb,
        titulo=f"Ejemplo: RGB del píxel ({FILA},{COLUMNA}) = {r},{g},{b}",
        save_figure=True,
        figure_save_path=output_folder / "t01_load_image_ejemplo.png",
    )


# Es buena costumbre usar este if para que no se ejecute código al importar el script.
if __name__ == "__main__":
    main()
