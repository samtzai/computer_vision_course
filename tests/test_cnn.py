"""Practice 8: the PyTorch CNN works without downloading CIFAR-10."""

import numpy as np
import torch
from torch import nn

from src.exercise_08.model import CLASS_NAMES, SimpleCNN, select_device
from src.exercise_08.t02_run_CNN import DEFAULT_IMAGE, predict, prepare_image
from src.utils import load_image


def test_output_is_logits_for_10_classes():
    model = SimpleCNN()
    logits = model(torch.rand(4, 3, 32, 32))
    assert logits.shape == (4, len(CLASS_NAMES))
    # No softmax inside the network: the outputs do not need to sum to 1
    assert not torch.allclose(logits.sum(dim=1), torch.ones(4))


def test_training_steps_reduce_the_loss():
    torch.manual_seed(0)
    model = SimpleCNN()
    x, y = torch.rand(16, 3, 32, 32), torch.randint(0, 10, (16,))
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    initial = loss_fn(model(x), y).item()
    for _ in range(20):
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
    assert loss.item() < initial


def test_inference_and_saving(tmp_path):
    device = select_device()
    model = SimpleCNN().to(device).eval()
    path = tmp_path / "m.pt"
    torch.save(model.state_dict(), path)
    loaded = SimpleCNN()
    loaded.load_state_dict(torch.load(path, weights_only=True))
    image = load_image(DEFAULT_IMAGE)
    assert prepare_image(image).shape == (1, 3, 32, 32)
    p = predict(loaded.eval(), image)
    assert p.shape == (10,) and np.isclose(p.sum(), 1.0, atol=1e-5)
