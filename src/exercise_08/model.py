"""Practice 8 · Simple convolutional network for CIFAR-10 (model.py).

Architecture equivalent to the classic CIFAR-10 tutorial:
3 convolutional layers (32, 64, 64 filters of 3x3) with max-pooling, and 2 dense layers.
The network returns *logits* (no softmax): ``nn.CrossEntropyLoss`` applies log-softmax
internally; softmax is only used at inference time to obtain probabilities.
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


def select_device() -> torch.device:
    """Use the NVIDIA GPU (CUDA) or Apple Silicon (MPS) if available; otherwise the CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
