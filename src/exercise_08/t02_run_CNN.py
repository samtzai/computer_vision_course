"""Práctica 8 · Inferencia con la CNN entrenada (t02_run_CNN.py).

Grupo: ________    Integrantes: ________________________________

Cómo ejecutarlo (primero entrena con t01_train_CNN.py):
    uv run python -m src.exercise_08.t02_run_CNN
    uv run python -m src.exercise_08.t02_run_CNN --image data/deep_learning/mi_imagen.jpg

Ejercicio P08.02
TODO:
    Crea un programa que cargue el modelo entrenado y prediga la clase de una imagen:
    - Carga los pesos ``outs/exercise_08/mi_modelo.pt`` generados por t01_train_CNN.py.
    - Pon la imagen al tamaño (32x32) y escala (RGB entre 0 y 1) con los que se entrenó la red.
    - Llama al modelo para obtener los logits y aplica softmax para tener probabilidades.
    Busca imágenes propias de alguna de las 10 clases de CIFAR-10, cópialas en
    ``data/deep_learning/`` y analiza los aciertos y fallos. Guarda las figuras en
    ``outs/exercise_08/prediccion_XXX.png``.

Respuesta:
    (Explica los resultados: ¿por qué falla en algunas imágenes?)
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import skimage.transform
import torch

from src.exercise_08.model import CLASS_NAMES, IMAGE_SIZE, SimpleCNN, seleccionar_dispositivo
from src.utils import REPO_ROOT, cargar_imagen, data_path, output_dir
from src.utils.viz import mostrar

output_folder = output_dir(__file__)
MODEL_PATH = output_folder / "mi_modelo.pt"
DEFAULT_IMAGE = data_path("deep_learning", "avion.jpg")


def preparar_imagen(image_rgb: np.ndarray) -> torch.Tensor:
    """Imagen H x W x 3 (uint8) -> tensor 1 x 3 x 32 x 32 con valores en [0, 1]."""
    image = image_rgb[:, :, :3].astype(np.float32) / 255.0
    image = skimage.transform.resize(image, (IMAGE_SIZE, IMAGE_SIZE), anti_aliasing=True)
    return torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).float()


def cargar_modelo(model_path: Path = MODEL_PATH, device=None) -> SimpleCNN:
    device = device or seleccionar_dispositivo()
    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"No existe {model_path}. Entrena primero: uv run python -m src.exercise_08.t01_train_CNN"
        )
    model = SimpleCNN()
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    return model.to(device).eval()


def predecir(model: SimpleCNN, image_rgb: np.ndarray) -> np.ndarray:
    """Devuelve el vector de probabilidades (softmax) de las 10 clases."""
    device = next(model.parameters()).device
    with torch.no_grad():
        logits = model(preparar_imagen(image_rgb).to(device))
        return torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Predice la clase CIFAR-10 de una imagen")
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    args = parser.parse_args(argv)
    image_path = args.image if args.image.is_absolute() else REPO_ROOT / args.image

    model = cargar_modelo()
    image_rgb = cargar_imagen(image_path)
    probabilidades = predecir(model, image_rgb)
    clase = int(probabilidades.argmax())
    for nombre, p in sorted(zip(CLASS_NAMES, probabilidades, strict=True), key=lambda t: -t[1]):
        print(f"{nombre:12s} {p:6.1%}")

    fig, ax = plt.subplots()
    ax.imshow(image_rgb)
    ax.set_title(f"Predicción: {CLASS_NAMES[clase]} ({probabilidades[clase]:.0%})")
    ax.set_axis_off()
    fig.savefig(output_folder / f"prediccion_{image_path.stem}.png", dpi=150)
    mostrar()


if __name__ == "__main__":
    main()
