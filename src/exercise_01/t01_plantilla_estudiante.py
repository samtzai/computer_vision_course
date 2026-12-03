"""Práctica 1 · Plantilla del estudiante (t01_plantilla_estudiante.py).

Grupo: ________    Integrantes: ________________________________

Cómo ejecutarlo:
    uv run python -m src.exercise_01.t01_plantilla_estudiante

Ejercicio P01.03
TODO:
    Modifica este script para que:
      1. Cargue cualquier otra imagen de ``data/`` (o una tuya, copiada en ``data/``).
      2. Escriba por pantalla el valor del píxel fila=30, columna=50.
      3. Muestre la imagen con vuestro nombre (o grupo) y el valor del píxel en el título.
      4. Guarde la figura en ``outs/exercise_01/figura_prueba.png``.
    Después haz commit y push de ``src/`` y ``outs/`` a vuestro repositorio.

Respuesta:
    (Explica qué imagen has elegido, qué valor tiene el píxel (30, 50) y qué significa.)
"""

from src.utils import cargar_imagen, data_path, output_dir, visualizar_imagen

FILA, COLUMNA = 30, 50
NOMBRE_ESTUDIANTE = "Nombre Apellido"  # TODO: pon aquí vuestro nombre o grupo


def main() -> None:
    output_folder = output_dir(__file__)

    # TODO: cambia la imagen por otra
    imagen_rgb = cargar_imagen(data_path("underwater", "Ancuti01.png"))

    # TODO: lee y escribe por pantalla el valor del píxel (FILA, COLUMNA)
    valor_pixel = None

    visualizar_imagen(
        imagen_rgb,
        titulo=f"{NOMBRE_ESTUDIANTE} - píxel ({FILA},{COLUMNA}) = {valor_pixel}",
        save_figure=True,
        figure_save_path=output_folder / "figura_prueba.png",
    )


if __name__ == "__main__":
    main()
