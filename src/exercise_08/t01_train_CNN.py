"""Practice 8 · Training a CNN on CIFAR-10 with PyTorch (t01_train_CNN.py).

Group: ________    Members: ________________________________

How to run it (the first run downloads CIFAR-10, ~170 MB, into data/cifar10/):
    uv run python -m src.exercise_08.t01_train_CNN
    uv run python -m src.exercise_08.t01_train_CNN --epochs 2      # quick test

Saves the weights to ``outs/exercise_08/my_model.pt`` and the learning curve to
``outs/exercise_08/training_curve.png``.

Exercise P08.01
TODO:
    Try to understand the training code of the neural network:
    - What does each layer of SimpleCNN (model.py) do? How many parameters does the network have?
    - What are an epoch, a batch and the Adam optimizer?
    - Why does the network return logits and not probabilities? Where is softmax applied?
    - Interpret the training curve: is there overfitting?

Answer:
    (Write your answer here.)
"""

import argparse

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.exercise_08.model import CLASS_NAMES, SimpleCNN, select_device
from src.utils import DATA_DIR, output_dir
from src.utils.viz import show

output_folder = output_dir(__file__)
MODEL_PATH = output_folder / "my_model.pt"


def load_data(batch_size: int = 64):
    # ToTensor converts the image into a C x H x W tensor with values between 0 and 1
    transform = transforms.ToTensor()
    root = DATA_DIR / "cifar10"
    train_set = datasets.CIFAR10(root, train=True, download=True, transform=transform)
    test_set = datasets.CIFAR10(root, train=False, download=True, transform=transform)
    return (
        DataLoader(train_set, batch_size=batch_size, shuffle=True),
        DataLoader(test_set, batch_size=256),
    )


def show_examples(dataset) -> None:
    fig = plt.figure(figsize=(8, 8))
    for i in range(25):
        image, label = dataset[i]
        ax = fig.add_subplot(5, 5, i + 1)
        ax.imshow(image.permute(1, 2, 0))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel(CLASS_NAMES[label])
    fig.savefig(output_folder / "cifar10_examples.png", dpi=150)
    show()


def evaluate(model, loader, loss_fn, device):
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss_sum += loss_fn(logits, y).item() * len(y)
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += len(y)
    return loss_sum / total, correct / total


def train(epochs: int = 10, batch_size: int = 64, lr: float = 1e-3):
    device = select_device()
    print(f"Training on: {device}")
    train_loader, test_loader = load_data(batch_size)
    show_examples(train_loader.dataset)

    model = SimpleCNN().to(device)
    print(model)
    print("Trainable parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))

    loss_fn = nn.CrossEntropyLoss()  # takes logits: applies log-softmax internally
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {"accuracy": [], "val_accuracy": []}
    for epoch in range(epochs):
        model.train()
        correct, total = 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += len(y)
        val_loss, val_acc = evaluate(model, test_loader, loss_fn, device)
        history["accuracy"].append(correct / total)
        history["val_accuracy"].append(val_acc)
        print(
            f"Epoch {epoch + 1}/{epochs}: accuracy={correct / total:.3f} "
            f"val_loss={val_loss:.3f} val_accuracy={val_acc:.3f}"
        )

    torch.save(model.state_dict(), MODEL_PATH)
    print(f"Weights saved to: {MODEL_PATH}")

    fig = plt.figure()
    plt.plot(range(1, epochs + 1), history["accuracy"], label="accuracy")
    plt.plot(range(1, epochs + 1), history["val_accuracy"], label="val_accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.ylim((0, 1))
    plt.legend(loc="lower right")
    fig.savefig(output_folder / "training_curve.png", dpi=150)
    show()
    return model, history


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Train a simple CNN on CIFAR-10")
    parser.add_argument("--epochs", type=int, default=10, help="number of training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="mini-batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="learning rate")
    args = parser.parse_args(argv)
    train(args.epochs, args.batch_size, args.lr)


if __name__ == "__main__":
    main()
