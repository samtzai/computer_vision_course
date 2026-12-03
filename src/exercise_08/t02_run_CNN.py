"""Practice 8 · Inference with the trained CNN (t02_run_CNN.py).

Group: ________    Members: ________________________________

How to run it (train first with t01_train_CNN.py):
    uv run python -m src.exercise_08.t02_run_CNN
    uv run python -m src.exercise_08.t02_run_CNN --image data/deep_learning/my_image.jpg

Exercise P08.02
TODO:
    Write a program that loads the trained model and predicts the class of an image:
    - Load the weights ``outs/exercise_08/my_model.pt`` produced by t01_train_CNN.py.
    - Bring the image to the size (32x32) and scale (RGB between 0 and 1) used for training.
    - Call the model to get the logits and apply softmax to obtain probabilities.
    Find your own images of some of the 10 CIFAR-10 classes, copy them into
    ``data/deep_learning/`` and analyze the hits and misses. Save the figures to
    ``outs/exercise_08/prediction_XXX.png``.

Answer:
    (Explain the results: why does it fail on some images?)
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import skimage.transform
import torch

from src.exercise_08.model import CLASS_NAMES, IMAGE_SIZE, SimpleCNN, select_device
from src.utils import REPO_ROOT, data_path, load_image, output_dir
from src.utils.viz import show

output_folder = output_dir(__file__)
MODEL_PATH = output_folder / "my_model.pt"
DEFAULT_IMAGE = data_path("deep_learning", "avion.jpg")


def prepare_image(image_rgb: np.ndarray) -> torch.Tensor:
    """H x W x 3 image (uint8) -> 1 x 3 x 32 x 32 tensor with values in [0, 1]."""
    image = image_rgb[:, :, :3].astype(np.float32) / 255.0
    image = skimage.transform.resize(image, (IMAGE_SIZE, IMAGE_SIZE), anti_aliasing=True)
    return torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).float()


def load_model(model_path: Path = MODEL_PATH, device=None) -> SimpleCNN:
    device = device or select_device()
    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"{model_path} does not exist. Train first: uv run python -m src.exercise_08.t01_train_CNN"
        )
    model = SimpleCNN()
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    return model.to(device).eval()


def predict(model: SimpleCNN, image_rgb: np.ndarray) -> np.ndarray:
    """Return the probability vector (softmax) over the 10 classes."""
    device = next(model.parameters()).device
    with torch.no_grad():
        logits = model(prepare_image(image_rgb).to(device))
        return torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Predict the CIFAR-10 class of an image")
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE, help="image to classify")
    args = parser.parse_args(argv)
    image_path = args.image if args.image.is_absolute() else REPO_ROOT / args.image

    model = load_model()
    image_rgb = load_image(image_path)
    probabilities = predict(model, image_rgb)
    predicted = int(probabilities.argmax())
    for name, p in sorted(zip(CLASS_NAMES, probabilities, strict=True), key=lambda t: -t[1]):
        print(f"{name:12s} {p:6.1%}")

    fig, ax = plt.subplots()
    ax.imshow(image_rgb)
    ax.set_title(f"Prediction: {CLASS_NAMES[predicted]} ({probabilities[predicted]:.0%})")
    ax.set_axis_off()
    fig.savefig(output_folder / f"prediction_{image_path.stem}.png", dpi=150)
    show()


if __name__ == "__main__":
    main()
