"""Practice 1 · Welcome to Python and NumPy (t00_welcome2python.py).

Warm-up script: Python basics (strings, lists, loops, conditionals) and NumPy
(arrays and matrices, which we will use to represent images).

How to run it (from the repository root):
    uv run python -m src.exercise_01.t00_welcome2python

Exercise P01.01
TODO:
    Run the script, understand each block and debug it step by step in VS Code
    (set a breakpoint and advance line by line). Make sure you have selected the
    interpreter of the ``.venv`` environment.

Answer:
    (Explain here, in your own words, what each block does and what you learned while debugging.)
"""

# To type less, we can give an alias to what we import:
import numpy as np


def main() -> None:
    # 1 - Printing text (a comment starts with a hash sign)
    print("This is a Python string")  # double quotes
    print("This is also a Python string")
    num1 = 1
    num2 = 0.5
    print(f"Text with the integer {num1} and the real number {num2} embedded in the string")

    # 2 - NumPy lets us work with arrays and matrices, much like MATLAB
    matrix1 = np.ones((8, 8))
    a = np.uint8(matrix1)
    print(a)
    b = np.uint8(np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]]))
    print(b)

    # We can access whole rows or columns of a matrix with the : operator
    a[0, :] = 0
    a[:, 0] = 0
    a[:, 7] = 0
    a[:, 3] = 2
    a[7, :] = 0
    print(a)

    # We can access sub-regions of the matrix with the bracket operator (slicing)
    a[2:5, 3:6] = 4
    print(a)

    # We can also create 3D matrices, perfect for storing images (height x width x channels)
    image_width = 100
    image_height = 100
    image = np.zeros((image_height, image_width, 3))
    print(image.shape)

    # In Python, a block is not delimited by begin-end or braces: it is indented.
    if image.shape[0] > 10:
        print("The image is large enough")
        print("this is inside the if")
    else:
        print("The image is small")
    print("this is not inside the else because it is not indented")

    # This for loop counts from zero to nine
    for i in range(10):
        print(i)

    my_list = ["dog", "cat", "elephant"]
    for element in my_list:
        print(element)

    for i, element in enumerate(my_list):
        print(i, element)

    for i in range(len(my_list)):
        print(i, my_list[i])


if __name__ == "__main__":
    main()
