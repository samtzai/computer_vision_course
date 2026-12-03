"""Práctica 6 (opcional) · Clasificación supervisada con kNN (t02_supervised_classification.py).

Grupo: ________    Integrantes: ________________________________

Práctica de ampliación: se hace si el calendario lo permite.
Se entrena un clasificador con dos imágenes etiquetadas (clase A: círculos y cuadrados;
clase B: estrellas) y se clasifican los objetos de una tercera imagen.

Cómo ejecutarlo:
    uv run python -m src.exercise_06.t02_supervised_classification --list
    uv run python -m src.exercise_06.t02_supervised_classification --test do_test_knn

Responde a cada pregunta en su bloque ``Respuesta:``.
Las figuras se guardan en ``outs/exercise_06/``.
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import OneHotEncoder

from src.exercise_05.t02_feature_extraction import extraer_descriptores
from src.utils import cargar_imagen, data_path, output_dir
from src.utils.cli import ejecutar, esperar_usuario
from src.utils.viz import mostrar

file_geometrias = data_path("color", "geometrias.png")
file_geometrias_reescalada = data_path("color", "geometrias_rescalada.png")
file_geometrias_circulo_cuadrado = data_path("color", "geometrias_circulos_cuadrados.png")
file_geometrias_estrellas = data_path("color", "geometrias_estrellas.png")

output_folder = output_dir(__file__)

CLASES = ["círculo/cuadrado", "estrella"]


def preparar_entrenamiento():
    """Devuelve X_train (n_muestras, n_descriptores) e y_train (n_muestras,) con clases 0/1."""
    _, desc_a = extraer_descriptores(cargar_imagen(file_geometrias_circulo_cuadrado))
    _, desc_b = extraer_descriptores(cargar_imagen(file_geometrias_estrellas))
    x_train = np.vstack((desc_a.to_numpy(dtype=float), desc_b.to_numpy(dtype=float)))
    y_train = np.concatenate((np.zeros(len(desc_a), dtype=int), np.ones(len(desc_b), dtype=int)))
    return x_train, y_train


def clasificar_imagen(model, file_test, nombre_figura, scaler=None):
    """Entrena ``model``, clasifica los objetos de ``file_test`` y pinta el resultado."""
    x_train, y_train = preparar_entrenamiento()
    image_rgb = cargar_imagen(file_test)
    label_image, desc_test = extraer_descriptores(image_rgb)
    x_test = desc_test.to_numpy(dtype=float)

    if scaler is not None:
        x_train = scaler.fit_transform(x_train)
        x_test = scaler.transform(x_test)

    model.fit(x_train, y_train)  # ENTRENAMIENTO
    y_prediccion = model.predict(x_test)  # CLASIFICACIÓN
    print("Clase predicha por objeto:", [CLASES[c] for c in y_prediccion])

    predicted_label_image = np.zeros_like(label_image)
    for blob_index, clase in zip(desc_test.index, y_prediccion, strict=True):
        predicted_label_image[label_image == blob_index] = clase + 1  # 0 = fondo

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.imshow(image_rgb)
    ax.imshow(predicted_label_image, alpha=0.6, cmap="brg")
    ax.set_title("1 = círculo/cuadrado, 2 = estrella")
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(output_folder / f"{nombre_figura}.png", dpi=150)
    mostrar()
    return y_prediccion


def do_test_knn():
    """kNN entrenado con círculos/cuadrados (clase A) y estrellas (clase B).

    Ejercicio P06.04
    TODO:
        Se extraen los descriptores geométricos de los blobs de dos imágenes:
        círculos y cuadrados (clase A) y estrellas (clase B), y se entrena un kNN.
        Analiza el código: es el punto de partida de los ejercicios siguientes.
        ¿Qué forma tienen X_train e y_train? ¿Qué es la codificación one-hot y cuándo hace falta?

    Respuesta:
        (Escribe aquí tu respuesta.)
    """
    # Con más de dos clases, la clase suele codificarse como vector one-hot:
    # clase 0 = [1, 0], clase 1 = [0, 1]; (perro, gato, oso) = [1,0,0], [0,1,0], [0,0,1].
    # scikit-learn acepta directamente etiquetas enteras, así que aquí sólo lo mostramos.
    _, y_train = preparar_entrenamiento()
    print(OneHotEncoder(sparse_output=False).fit_transform(y_train.reshape(-1, 1))[:3])

    return clasificar_imagen(KNeighborsClassifier(n_neighbors=3), file_geometrias, "test_knn")


def do_test_knn_1():
    """kNN sobre datos con cambio de dominio (imagen reescalada).

    Ejercicio P06.05
    TODO:
        Ahora la imagen de test está reescalada: el clasificador trabaja con datos nunca vistos
        y con cambio de dominio (objetos algo más grandes). Como el área es el descriptor de
        mayor rango, domina las distancias del kNN.
        Corrige la preponderancia del área normalizando los descriptores, a mano o con
        sklearn.preprocessing.MinMaxScaler / StandardScaler (parámetro scaler de
        clasificar_imagen).
        Guarda los resultados en outs/exercise_06/test_knn_1_XXX.png

    Respuesta:
        (Compara el resultado con y sin normalizar y explica por qué cambia.)
    """
    return clasificar_imagen(
        KNeighborsClassifier(n_neighbors=3), file_geometrias_reescalada, "test_knn_1_sin_normalizar"
    )


def do_test_knn_2():
    """Cambio de clasificador (Naive Bayes u otro).

    Ejercicio P06.06
    TODO:
        scikit-learn permite cambiar el clasificador simplemente cambiando el constructor.
        Repite el ejercicio anterior con un clasificador Naive Bayes
        (sklearn.naive_bayes.GaussianNB) u otro que se te ocurra (árbol, SVM, random forest).
        Guarda los resultados en outs/exercise_06/test_knn_2_XXX.png

    Respuesta:
        (Compara los clasificadores.)
    """


TESTS = {f.__name__: f for f in (do_test_knn, do_test_knn_1, do_test_knn_2)}

if __name__ == "__main__":
    ejecutar(TESTS, por_defecto=["do_test_knn"])
    esperar_usuario()
