"""Práctica 8 · Entrenamiento de una CNN en CIFAR-10 con PyTorch (t01_train_CNN.py).

Grupo: ________    Integrantes: ________________________________

Cómo ejecutarlo (la primera vez descarga CIFAR-10, ~170 MB, en data/cifar10/):
    uv run python -m src.exercise_08.t01_train_CNN
    uv run python -m src.exercise_08.t01_train_CNN --epochs 2      # prueba rápida

Guarda los pesos en ``outs/exercise_08/mi_modelo.pt`` y la curva de aprendizaje en
``outs/exercise_08/curva_entrenamiento.png``.

Ejercicio P08.01
TODO:
    Trata de entender el código de entrenamiento de la red neuronal:
    - ¿Qué hace cada capa de SimpleCNN (model.py)? ¿Cuántos parámetros tiene la red?
    - ¿Qué es una época, un batch y el optimizador Adam?
    - ¿Por qué la red devuelve logits y no probabilidades? ¿Dónde se aplica la softmax?
    - Interpreta la curva de entrenamiento: ¿hay sobreajuste (overfitting)?

Respuesta:
    (Escribe aquí tu respuesta.)
"""

import argparse

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.exercise_08.model import CLASS_NAMES, SimpleCNN, seleccionar_dispositivo
from src.utils import DATA_DIR, output_dir
from src.utils.viz import mostrar

output_folder = output_dir(__file__)
MODEL_PATH = output_folder / "mi_modelo.pt"


def cargar_datos(batch_size: int = 64):
    # ToTensor convierte la imagen a tensor C x H x W con valores entre 0 y 1
    transform = transforms.ToTensor()
    root = DATA_DIR / "cifar10"
    train = datasets.CIFAR10(root, train=True, download=True, transform=transform)
    test = datasets.CIFAR10(root, train=False, download=True, transform=transform)
    return (
        DataLoader(train, batch_size=batch_size, shuffle=True),
        DataLoader(test, batch_size=256),
    )


def mostrar_ejemplos(dataset) -> None:
    fig = plt.figure(figsize=(8, 8))
    for i in range(25):
        imagen, etiqueta = dataset[i]
        ax = fig.add_subplot(5, 5, i + 1)
        ax.imshow(imagen.permute(1, 2, 0))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel(CLASS_NAMES[etiqueta])
    fig.savefig(output_folder / "ejemplos_cifar10.png", dpi=150)
    mostrar()


def evaluar(model, loader, loss_fn, device):
    model.eval()
    total, correctos, perdida = 0, 0, 0.0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            perdida += loss_fn(logits, y).item() * len(y)
            correctos += (logits.argmax(dim=1) == y).sum().item()
            total += len(y)
    return perdida / total, correctos / total


def entrenar(epochs: int = 10, batch_size: int = 64, lr: float = 1e-3):
    device = seleccionar_dispositivo()
    print(f"Entrenando en: {device}")
    train_loader, test_loader = cargar_datos(batch_size)
    mostrar_ejemplos(train_loader.dataset)

    model = SimpleCNN().to(device)
    print(model)
    print("Parámetros entrenables:", sum(p.numel() for p in model.parameters() if p.requires_grad))

    loss_fn = nn.CrossEntropyLoss()  # recibe logits: aplica log-softmax internamente
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    historia = {"accuracy": [], "val_accuracy": []}
    for epoch in range(epochs):
        model.train()
        correctos, total = 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()
            correctos += (logits.argmax(dim=1) == y).sum().item()
            total += len(y)
        val_loss, val_acc = evaluar(model, test_loader, loss_fn, device)
        historia["accuracy"].append(correctos / total)
        historia["val_accuracy"].append(val_acc)
        print(
            f"Época {epoch + 1}/{epochs}: accuracy={correctos / total:.3f} "
            f"val_loss={val_loss:.3f} val_accuracy={val_acc:.3f}"
        )

    torch.save(model.state_dict(), MODEL_PATH)
    print(f"Pesos guardados en: {MODEL_PATH}")

    fig = plt.figure()
    plt.plot(range(1, epochs + 1), historia["accuracy"], label="accuracy")
    plt.plot(range(1, epochs + 1), historia["val_accuracy"], label="val_accuracy")
    plt.xlabel("Época")
    plt.ylabel("Accuracy")
    plt.ylim((0, 1))
    plt.legend(loc="lower right")
    fig.savefig(output_folder / "curva_entrenamiento.png", dpi=150)
    mostrar()
    return model, historia


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Entrena una CNN sencilla en CIFAR-10")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args(argv)
    entrenar(args.epochs, args.batch_size, args.lr)


if __name__ == "__main__":
    main()
