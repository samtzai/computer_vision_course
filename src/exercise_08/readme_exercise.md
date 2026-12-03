# Práctica 8 · Introducción al *deep learning* con PyTorch

> **Objetivo:** entender cómo se entrena una red neuronal convolucional (CNN) que aprende
> sus propios descriptores, y usarla para predecir la clase de imágenes nuevas.
>
> **Scripts:** `model.py` (arquitectura), `t01_train_CNN.py` (P08.01, entrenamiento),
> `t02_run_CNN.py` (P08.02, inferencia) · **Salidas:** `outs/exercise_08/`

## 1. ¿Qué cambia con el *deep learning*?

El *deep learning* está detrás del coche autónomo, los traductores automáticos, AlphaGo o
muchos sistemas de diagnóstico médico. Daremos un seminario sobre esta tecnología en las
charlas de empresa de la asignatura.

En las prácticas 5–7 **diseñábamos** los descriptores (área, excentricidad, color Lab,
LBP…) y después un clasificador los usaba. Una **red convolucional** aprende a la vez los
descriptores y el clasificador directamente de los píxeles:

- Las capas **convolucionales** son bancos de filtros (como los de la práctica 4) cuyos
  pesos $h(i,j)$ **se aprenden**. Las primeras capas aprenden bordes y texturas; las
  profundas, partes de objetos.
- La no linealidad **ReLU**, $\max(0, x)$, permite componer funciones complejas.
- El **max-pooling** reduce la resolución y da cierta invariancia a pequeñas traslaciones.
- Las capas **densas** finales actúan como clasificador y producen un *logit* $z_c$ por
  clase.

![Arquitectura de SimpleCNN](../../docs/figures/08_cnn_simple.webp)

## 2. Entrenamiento

La red devuelve **logits** $\mathbf z$. La **softmax** los convierte en probabilidades:

$$p_c = \operatorname{softmax}(\mathbf z)_c = \frac{e^{z_c}}{\sum_{k} e^{z_k}}$$

y la función de coste es la **entropía cruzada** con la clase verdadera $y$:

$$\mathcal L = -\log p_y$$

En PyTorch, `nn.CrossEntropyLoss` recibe directamente los **logits** y aplica
internamente log-softmax (es más estable numéricamente). Por eso `SimpleCNN` **no** tiene
softmax: sólo se aplica en inferencia (`t02_run_CNN.py`) para obtener probabilidades.

Los pesos $\theta$ se ajustan por **descenso del gradiente** (aquí con el optimizador
**Adam**); el gradiente se calcula con *backpropagation* (`loss.backward()`):

$$\theta \leftarrow \theta - \eta\,\nabla_\theta \mathcal L$$

Vocabulario:

- **Batch:** grupo de imágenes con el que se calcula cada paso del gradiente (`--batch-size`).
- **Época:** una pasada completa por todo el conjunto de entrenamiento (`--epochs`).
- **Tasa de aprendizaje $\eta$:** tamaño del paso (`--lr`).
- **Sobreajuste (*overfitting*):** la *accuracy* de entrenamiento sigue subiendo pero la
  de validación se estanca o baja: la red memoriza en lugar de generalizar.

### Conjunto de datos: CIFAR-10

60 000 imágenes en color de $32\times32$ de 10 clases (*airplane, automobile, bird, cat,
deer, dog, frog, horse, ship, truck*): 50 000 de entrenamiento y 10 000 de test.
`torchvision` lo descarga la primera vez (~170 MB) en `data/cifar10/` (ignorado por Git).

### Dispositivo

`seleccionar_dispositivo()` usa la GPU NVIDIA (**CUDA**) o Apple Silicon (**MPS**) si
existen y, si no, la **CPU**. En CPU, unas pocas épocas tardan unos minutos: usa
`--epochs 2` para una prueba rápida.

## 3. Tareas

### P08.01 · Entender el entrenamiento (`t01_train_CNN.py`)

```bash
uv run python -m src.exercise_08.t01_train_CNN --epochs 2       # prueba rápida
uv run python -m src.exercise_08.t01_train_CNN                  # 10 épocas
make train-cnn                                                  # equivalente
```

Genera `outs/exercise_08/ejemplos_cifar10.png`, `curva_entrenamiento.png` y los pesos
`mi_modelo.pt` (los pesos **no** se suben a Git).

Responde en el bloque `Respuesta:`:

1. ¿Qué hace cada capa de `SimpleCNN` (`model.py`)? ¿Cuántos parámetros tiene? Comprueba
   las dimensiones: $32 \xrightarrow{\text{conv }3\times3} 30 \xrightarrow{\text{pool}} 15
   \xrightarrow{\text{conv}} 13 \xrightarrow{\text{pool}} 6 \xrightarrow{\text{conv}} 4$,
   y $64\cdot4\cdot4 = 1024$ entradas a la primera capa densa.
2. ¿Qué es una época, un batch y el optimizador Adam?
3. ¿Por qué la red devuelve logits? ¿Dónde se aplica la softmax?
4. Interpreta la curva de entrenamiento: ¿hay sobreajuste?

### P08.02 · Usar el modelo entrenado (`t02_run_CNN.py`)

```bash
uv run python -m src.exercise_08.t02_run_CNN                                   # data/deep_learning/avion.jpg
uv run python -m src.exercise_08.t02_run_CNN --image data/deep_learning/mi_imagen.jpg
```

1. Carga los pesos `outs/exercise_08/mi_modelo.pt`.
2. Prepara la imagen igual que en el entrenamiento: RGB, $32\times32$, valores en $[0,1]$,
   tensor $1\times3\times32\times32$.
3. Obtén los logits, aplica softmax e imprime la clase más probable y su probabilidad.
4. Busca imágenes propias de alguna de las 10 clases, cópialas en `data/deep_learning/` y
   analiza aciertos y fallos (`outs/exercise_08/prediccion_XXX.png`). ¿Por qué falla en
   algunas? (Piensa en la resolución de 32×32, el encuadre y el dominio de CIFAR-10.)
