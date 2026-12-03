"""Práctica 8 · Red convolucional sencilla para CIFAR-10 (model.py).

Arquitectura equivalente a la del tutorial clásico de CIFAR-10:
3 capas convolucionales (32, 64, 64 filtros 3x3) con max-pooling, y 2 capas densas.
La red devuelve *logits* (sin softmax): ``nn.CrossEntropyLoss`` aplica internamente
log-softmax; la softmax sólo se usa en inferencia para obtener probabilidades.
"""

import torch
from torch import nn

CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]
IMAGE_SIZE = 32


class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int = len(CLASS_NAMES)) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3),  # 32x32 -> 30x30
            nn.ReLU(),
            nn.MaxPool2d(2),  # -> 15x15
            nn.Conv2d(32, 64, kernel_size=3),  # -> 13x13
            nn.ReLU(),
            nn.MaxPool2d(2),  # -> 6x6
            nn.Conv2d(64, 64, kernel_size=3),  # -> 4x4
            nn.ReLU(),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),  # logits
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def seleccionar_dispositivo() -> torch.device:
    """Usa la GPU NVIDIA (CUDA) o Apple Silicon (MPS) si existen; si no, la CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
