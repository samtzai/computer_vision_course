"""Práctica 8: la CNN en PyTorch funciona sin descargar CIFAR-10."""

import numpy as np
import torch
from torch import nn

from src.exercise_08.model import CLASS_NAMES, SimpleCNN, seleccionar_dispositivo
from src.exercise_08.t02_run_CNN import DEFAULT_IMAGE, predecir, preparar_imagen
from src.utils import cargar_imagen


def test_salida_son_logits_de_10_clases():
    model = SimpleCNN()
    logits = model(torch.rand(4, 3, 32, 32))
    assert logits.shape == (4, len(CLASS_NAMES))
    # Sin softmax en la red: las salidas no tienen por qué sumar 1
    assert not torch.allclose(logits.sum(dim=1), torch.ones(4))


def test_un_paso_de_entrenamiento_reduce_la_perdida():
    torch.manual_seed(0)
    model = SimpleCNN()
    x, y = torch.rand(16, 3, 32, 32), torch.randint(0, 10, (16,))
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    inicial = loss_fn(model(x), y).item()
    for _ in range(20):
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
    assert loss.item() < inicial


def test_inferencia_y_guardado(tmp_path):
    device = seleccionar_dispositivo()
    model = SimpleCNN().to(device).eval()
    ruta = tmp_path / "m.pt"
    torch.save(model.state_dict(), ruta)
    cargado = SimpleCNN()
    cargado.load_state_dict(torch.load(ruta, weights_only=True))
    image = cargar_imagen(DEFAULT_IMAGE)
    assert preparar_imagen(image).shape == (1, 3, 32, 32)
    p = predecir(cargado.eval(), image)
    assert p.shape == (10,) and np.isclose(p.sum(), 1.0, atol=1e-5)
