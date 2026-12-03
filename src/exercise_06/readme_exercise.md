# Practice 6 (optional / extension) · Geometric descriptors and classification

> **Extension practice:** covered only if the course schedule allows it (see
> [docs/calendar.md](../../docs/calendar.md)). Even if it is not graded, the theory is
> worth reading: it is the foundation of practice 8.
>
> **Goal:** learn from examples. Group objects (unsupervised, K-Means) and classify them
> (supervised, kNN) using the geometric descriptors from practice 5.
>
> **Scripts:** `t01_unsupervised_classification.py` (P06.01–03),
> `t02_supervised_classification.py` (P06.04–06) · **Outputs:** `outs/exercise_06/`

## 1. The concept of *machine learning*

Explicitly programming an algorithm that tells dogs from cats is not trivial; in fact, it
is practically impossible:

![Hand-coding a function to tell dogs from cats](../../docs/figures/06_perros_gatos_a_pelo.webp)

*Source: Tecnalia.*

Almost from the start, image processing was combined with **machine learning** algorithms
that learn from examples. The usual tasks are:

- **Classification**: predicting whether an object is present in the image.
- **Localization / detection**: locating the objects of a class by giving their
  coordinates.
- **Semantic segmentation**: assigning each pixel the class it belongs to.
- **Instance segmentation**: assigning each pixel to a specific instance.
- **Regression**: counting people, measuring the quality of a product…

![Computer vision tasks](../../docs/figures/06_tareas_vision.webp)

*Source: Tecnalia.*

Here we focus on **classification**. A learning system has two phases:

- **Training:** it observes examples and associates their features with a class by
  minimizing a cost function.
- **Prediction (inference):** it receives unseen data and predicts its class.

![Architecture of a learning system in computer vision](../../docs/figures/06_arquitectura_ml.webp)

*Source: Tecnalia.*

## 2. The concept of a descriptor

An image contains too much data for a classifier: a $256\times256$ grayscale image has
65,536 values between 0 and 255, and it is not possible to establish a direct mapping
between all of them and a class. That is why we define the **feature vector**
(descriptor): a few numbers that describe an image or a region of it.

| Type | Examples |
|---|---|
| Color | Color histogram; mean of R, G, B or of L, a, b over a neighborhood |
| Texture | *Local Binary Patterns* (LBP); Gabor filter bank |
| Shape | Labeling properties: area, eccentricity, solidity… (practice 5) |
| Combined | Dense SIFT, Dense SURF, mean and variance of Lab over the neighborhood |

The computer vision engineer's job is to choose the descriptors that best describe the
image **for each application**.

## 3. Supervised learning

Imagine images of pears and apples described by two numbers: the **eccentricity** of their
shape and the mean of the **a** channel (red–green opponency). Each image is a point
$\mathbf{x}=(x_1, x_2)$ in the **feature space**:

![Pears and apples in the feature space](../../docs/figures/06_arquitectura_ml_clasificador.webp)

*Source: Tecnalia.*

### 3.1 K-nearest neighbors (kNN)

It computes the distance from the new element to all the labeled examples, keeps the $K$
closest ones and estimates the probability of each class as the fraction of neighbors
belonging to that class:

$$d(\mathbf{x},\mathbf{x}_k) = \lVert \mathbf{x}-\mathbf{x}_k\rVert_2 \qquad
P(c\mid\mathbf{x}) = \frac{1}{K}\sum_{k\in\mathcal{N}_K(\mathbf{x})}\mathbb{1}[y_k=c]$$

![K-nearest neighbors](../../docs/figures/06_knn.webp)

- Very simple to apply.
- It requires good features: if one is irrelevant or has a **much larger range** (e.g.
  area versus eccentricity), it dominates the distance → features must be **normalized**.
- Slow: it compares against every example.

### 3.2 Euclidean distance to the centroid

For each class we compute its **centroid** (the mean of its examples) and assign the
element to the class whose centroid is closest:

$$\boldsymbol\mu_c = \frac{1}{n_c}\sum_{y_k=c}\mathbf{x}_k \qquad
\hat y = \arg\min_c \lVert \mathbf{x}-\boldsymbol\mu_c\rVert_2$$

![Euclidean distance to the centroid](../../docs/figures/06_distancia_centroide.webp)

There are many other classifiers (Naive Bayes, decision trees, SVMs, *random forests*,
neural networks…) that delimit the region of each class in different ways and give the
probability of membership. In `scikit-learn` they all share the
`fit(X, y)` / `predict(X)` / `predict_proba(X)` interface.

## 4. Unsupervised learning: K-Means

In supervised learning we know the class of each sample; in **unsupervised** learning we
only know the distances between samples in the feature space. **K-Means** automatically
generates $K$ groups (*clusters*) whose members are close to each other, by minimizing:

$$J = \sum_{c=1}^{K}\sum_{\mathbf{x}\in C_c}\lVert\mathbf{x}-\boldsymbol\mu_c\rVert^2$$

Algorithm: (1) initialize $K$ centers; (2) assign each point to the nearest center;
(3) recompute each center as the mean of its points; (4) repeat 2–3 until convergence.

![K-Means algorithm](../../docs/figures/06_kmeans.webp)

## 5. Tasks

In this practice we learn with **geometric descriptors** (those in
`src/exercise_05/t02_feature_extraction.py`).

```bash
uv run python -m src.exercise_06.t01_unsupervised_classification --test all
uv run python -m src.exercise_06.t02_supervised_classification --test do_test_knn_1
```

| Exercise | Function | What to do |
|---|---|---|
| P06.01 | `do_test_kmeans` | Group the shapes with K-Means; vary `number_of_clusters` |
| P06.02 | `do_test_kmeans_1` | Choose descriptors that separate {squares, circles} from stars |
| P06.03 | `do_test_kmeans_2` | Normalize and include the area; compare with and without normalization |
| P06.04 | `do_test_knn` | Train a kNN with two labeled images; `X_train`, `y_train`, *one-hot* |
| P06.05 | `do_test_knn_1` | Rescaled image (domain shift): normalize with `MinMaxScaler`/`StandardScaler` |
| P06.06 | `do_test_knn_2` | Switch to `GaussianNB` or another classifier |

Save the figures in `outs/exercise_06/`, answer in the `Answer:` blocks and push your
changes.
