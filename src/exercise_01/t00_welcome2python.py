"""Práctica 1 · Bienvenida a Python y NumPy (t00_welcome2python.py).

Script de calentamiento: lo básico de Python (textos, listas, bucles, condicionales)
y de NumPy (arrays y matrices, que usaremos para representar imágenes).

Cómo ejecutarlo (desde la raíz del repositorio):
    uv run python -m src.exercise_01.t00_welcome2python

Ejercicio P01.01
TODO:
    Ejecuta el script, entiende cada bloque y depúralo paso a paso en VS Code
    (pon un punto de ruptura y avanza línea a línea). Asegúrate de haber
    seleccionado el intérprete del entorno ``.venv``.

Respuesta:
    (Explica aquí, con tus palabras, qué hace cada bloque y qué has aprendido al depurar.)
"""

# Para escribir menos puedo poner alias a lo que importo:
import numpy as np


def main() -> None:
    # 1 - Visualizar textos (un comentario se hace con almohadilla)
    print("Esto es un texto de python")  # comilla doble
    print("Esto también es un texto de python")
    num1 = 1
    num2 = 0.5
    print(f"Texto con el número entero {num1} y el número real {num2} metidos en la cadena")

    # 2 - NumPy nos permite trabajar con arrays y matrices, de forma muy parecida a Matlab
    matriz1 = np.ones((8, 8))
    a = np.uint8(matriz1)
    print(a)
    b = np.uint8(np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]]))
    print(b)

    # Podemos acceder a todas las filas o columnas de una matriz mediante el operador :
    a[0, :] = 0
    a[:, 0] = 0
    a[:, 7] = 0
    a[:, 3] = 2
    a[7, :] = 0
    print(a)

    # Podemos acceder a subregiones de la matriz con el operador corchete (slicing)
    a[2:5, 3:6] = 4
    print(a)

    # También podemos crear matrices 3D, perfectas para guardar imágenes (alto x ancho x canales)
    ancho_imagen = 100
    alto_imagen = 100
    imagen = np.zeros((alto_imagen, ancho_imagen, 3))
    print(imagen.shape)

    # En Python el alcance de un bloque no usa begin-end ni llaves: se indenta.
    if imagen.shape[0] > 10:
        print("La imagen es suficientemente grande")
        print("esto está dentro del if")
    else:
        print("La imagen es pequeña")
    print("esto no está dentro del else porque no está indentado")

    # Este for cuenta de cero a nueve
    for i in range(10):
        print(i)

    milista = ["perro", "gato", "elefante"]
    for elemento in milista:
        print(elemento)

    for i, elemento in enumerate(milista):
        print(i, elemento)

    for i in range(len(milista)):
        print(i, milista[i])


if __name__ == "__main__":
    main()
