# Practice 8 · Introduction to *deep learning* with PyTorch

> **Goal:** understand how a convolutional neural network (CNN) that learns its own
> descriptors is trained, and use it to predict the class of new images.
>
> **Scripts:** `model.py` (architecture), `t01_train_CNN.py` (P08.01, training),
> `t02_run_CNN.py` (P08.02, inference) · **Outputs:** `outs/exercise_08/`

## 1. What changes with *deep learning*?

*Deep learning* is behind self-driving cars, machine translation, AlphaGo and many medical
diagnosis systems. We will give a seminar on this technology during the course's industry
talks.

In practices 5–7 we **designed** the descriptors (area, eccentricity, Lab color, LBP…)
and a classifier then used them. A **convolutional network** learns both the descriptors
and the classifier directly from the pixels:

- **Convolutional** layers are filter banks (like those in practice 4) whose weights
  $h(i,j)$ **are learned**. The first layers learn edges and textures; the deeper ones,
  object parts.
- The **ReLU** non-linearity, $\max(0, x)$, makes it possible to compose complex
  functions.
- **Max-pooling** reduces the resolution and provides some invariance to small
  translations.
- The final **dense** layers act as the classifier and produce one *logit* $z_c$ per
  class.

![SimpleCNN architecture](../../docs/figures/08_cnn_simple.webp)

## 2. Training

The network returns **logits** $\mathbf z$. The **softmax** turns them into
probabilities:

$$p_c = \operatorname{softmax}(\mathbf z)_c = \frac{e^{z_c}}{\sum_{k} e^{z_k}}$$

and the cost function is the **cross-entropy** with the true class $y$:

$$\mathcal L = -\log p_y$$

In PyTorch, `nn.CrossEntropyLoss` takes the **logits** directly and applies log-softmax
internally (which is more numerically stable). That is why `SimpleCNN` has **no** softmax:
it is applied only at inference time (`t02_run_CNN.py`) to obtain probabilities.

The weights $\theta$ are adjusted by **gradient descent** (here with the **Adam**
optimizer); the gradient is computed with *backpropagation* (`loss.backward()`):

$$\theta \leftarrow \theta - \eta\,\nabla_\theta \mathcal L$$

Vocabulary:

- **Batch:** the group of images used to compute each gradient step (`--batch-size`).
- **Epoch:** one full pass over the whole training set (`--epochs`).
- **Learning rate $\eta$:** the step size (`--lr`).
- **Overfitting:** the training *accuracy* keeps rising but the validation accuracy
  stalls or drops: the network memorizes instead of generalizing.

### Dataset: CIFAR-10

60,000 $32\times32$ color images from 10 classes (*airplane, automobile, bird, cat, deer,
dog, frog, horse, ship, truck*): 50,000 for training and 10,000 for testing.
`torchvision` downloads it the first time (~170 MB) into `data/cifar10/` (ignored by
Git).

### Device

`select_device()` uses an NVIDIA GPU (**CUDA**) or Apple Silicon (**MPS**) if available
and, otherwise, the **CPU**. On a CPU, a few epochs take a few minutes: use `--epochs 2`
for a quick test.

## 3. Tasks

### P08.01 · Understanding training (`t01_train_CNN.py`)

```bash
uv run python -m src.exercise_08.t01_train_CNN --epochs 2       # quick test
uv run python -m src.exercise_08.t01_train_CNN                  # 10 epochs
make train-cnn                                                  # equivalent
```

It produces `outs/exercise_08/cifar10_examples.png`, `training_curve.png` and the weights
`my_model.pt` (the weights are **not** committed to Git).

Answer in the `Answer:` block:

1. What does each layer of `SimpleCNN` (`model.py`) do? How many parameters does it have?
   Check the dimensions: $32 \xrightarrow{\text{conv }3\times3} 30 \xrightarrow{\text{pool}} 15
   \xrightarrow{\text{conv}} 13 \xrightarrow{\text{pool}} 6 \xrightarrow{\text{conv}} 4$,
   and $64\cdot4\cdot4 = 1024$ inputs to the first dense layer.
2. What are an epoch, a batch and the Adam optimizer?
3. Why does the network return logits? Where is the softmax applied?
4. Interpret the training curve: is there overfitting?

### P08.02 · Using the trained model (`t02_run_CNN.py`)

```bash
uv run python -m src.exercise_08.t02_run_CNN                                   # data/deep_learning/avion.jpg
uv run python -m src.exercise_08.t02_run_CNN --image data/deep_learning/my_image.jpg
```

1. Load the weights `outs/exercise_08/my_model.pt`.
2. Prepare the image exactly as in training: RGB, $32\times32$, values in $[0,1]$, a
   $1\times3\times32\times32$ tensor.
3. Get the logits, apply softmax and print the most likely class and its probability.
4. Find your own images of some of the 10 classes, copy them into `data/deep_learning/`
   and analyze the hits and misses (`outs/exercise_08/prediction_XXX.png`). Why does it
   fail on some of them? (Think about the 32×32 resolution, the framing and the CIFAR-10
   domain.)
