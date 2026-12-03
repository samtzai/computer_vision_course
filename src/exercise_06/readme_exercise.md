# Práctica 6 (opcional / ampliación) · Descriptores geométricos y clasificación

> **Práctica de ampliación:** se hace si el calendario del curso lo permite (consulta
> [docs/calendario.md](../../docs/calendario.md)). Aunque no se evalúe, merece la pena
> leer la teoría: es la base de la práctica 8.
>
> **Objetivo:** aprender de ejemplos. Agrupar objetos (no supervisado, K-Means) y
> clasificarlos (supervisado, kNN) a partir de los descriptores geométricos de la práctica 5.
>
> **Scripts:** `t01_unsupervised_classification.py` (P06.01–03),
> `t02_supervised_classification.py` (P06.04–06) · **Salidas:** `outs/exercise_06/`

## 1. Concepto de *machine learning*

Programar explícitamente un algoritmo que distinga perros de gatos no es trivial; más bien
imposible:

![Programando «a pelo» una función para distinguir perros y gatos](../../docs/figures/06_perros_gatos_a_pelo.webp)

*Fuente: Tecnalia.*

Casi desde sus comienzos, el procesamiento de imagen se combinó con algoritmos de
**aprendizaje automático** que aprenden de ejemplos. Las tareas habituales son:

- **Clasificación**: predecir si un objeto está presente en la imagen.
- **Localización / detección**: localizar los objetos de una clase dando sus coordenadas.
- **Segmentación semántica**: asociar a cada píxel la clase a la que pertenece.
- **Segmentación de instancias**: asociar cada píxel a una instancia concreta.
- **Regresión**: contar personas, medir la calidad de un producto…

![Tareas de visión artificial](../../docs/figures/06_tareas_vision.webp)

*Fuente: Tecnalia.*

Aquí nos centramos en la **clasificación**. Un sistema de aprendizaje tiene dos fases:

- **Entrenamiento:** observa ejemplos y asocia sus características con una clase
  minimizando una función de coste.
- **Predicción (inferencia):** recibe datos nunca vistos y predice su clase.

![Arquitectura de un sistema de aprendizaje en visión artificial](../../docs/figures/06_arquitectura_ml.webp)

*Fuente: Tecnalia.*

## 2. Concepto de descriptor

Una imagen tiene demasiados datos para un clasificador: una imagen en gris de
$256\times256$ tiene 65 536 valores entre 0 y 255, y no es posible establecer un mapeo
directo entre todos ellos y una clase. Por eso definimos el **vector de características**
(descriptor): unos pocos números que describen una imagen o una zona de ella.

| Tipo | Ejemplos |
|---|---|
| Color | Histograma de color; media de R, G, B o de L, a, b en una vecindad |
| Textura | *Local Binary Patterns* (LBP); banco de filtros de Gabor |
| Forma | Propiedades del etiquetado: área, excentricidad, solidez… (práctica 5) |
| Combinados | Dense SIFT, Dense SURF, media y varianza de Lab en la vecindad |

El trabajo del ingeniero de visión es elegir los descriptores que mejor describan la
imagen **para cada aplicación**.

## 3. Aprendizaje supervisado

Imagina imágenes de peras y manzanas descritas por dos números: la **excentricidad** de su
forma y la media del canal **a** (oposición rojo–verde). Cada imagen es un punto
$\mathbf{x}=(x_1, x_2)$ en el **espacio de características**:

![Peras y manzanas en el espacio de características](../../docs/figures/06_arquitectura_ml_clasificador.webp)

*Fuente: Tecnalia.*

### 3.1 K vecinos más cercanos (kNN)

Calcula la distancia del nuevo elemento a todos los ejemplos etiquetados, se queda con los
$K$ más cercanos y estima la probabilidad de cada clase como la fracción de vecinos de esa
clase:

$$d(\mathbf{x},\mathbf{x}_k) = \lVert \mathbf{x}-\mathbf{x}_k\rVert_2 \qquad
P(c\mid\mathbf{x}) = \frac{1}{K}\sum_{k\in\mathcal{N}_K(\mathbf{x})}\mathbb{1}[y_k=c]$$

![K vecinos más cercanos](../../docs/figures/06_knn.webp)

- Muy sencillo de aplicar.
- Requiere buenas características: si una es irrelevante o tiene un **rango mucho mayor**
  (p. ej. el área frente a la excentricidad), domina la distancia → hay que **normalizar**.
- Lento: compara con todos los ejemplos.

### 3.2 Distancia euclídea al centroide

Para cada clase se calcula su **centroide** (la media de sus ejemplos) y el elemento se
asigna a la clase cuyo centroide está más cerca:

$$\boldsymbol\mu_c = \frac{1}{n_c}\sum_{y_k=c}\mathbf{x}_k \qquad
\hat y = \arg\min_c \lVert \mathbf{x}-\boldsymbol\mu_c\rVert_2$$

![Distancia euclídea al centroide](../../docs/figures/06_distancia_centroide.webp)

Existen muchos otros clasificadores (Naive Bayes, árboles, SVM, *random forest*, redes
neuronales…) que delimitan de distintas formas la región de cada clase y dan la
probabilidad de pertenencia. En `scikit-learn` todos comparten la interfaz
`fit(X, y)` / `predict(X)` / `predict_proba(X)`.

## 4. Aprendizaje no supervisado: K-Means

En el aprendizaje supervisado conocemos la clase de cada muestra; en el **no
supervisado** sólo conocemos las distancias entre muestras en el espacio de
características. **K-Means** genera automáticamente $K$ grupos (*clusters*) cuyos miembros
están próximos entre sí, minimizando:

$$J = \sum_{c=1}^{K}\sum_{\mathbf{x}\in C_c}\lVert\mathbf{x}-\boldsymbol\mu_c\rVert^2$$

Algoritmo: (1) inicializa $K$ centros; (2) asigna cada punto al centro más cercano;
(3) recalcula cada centro como la media de sus puntos; (4) repite 2–3 hasta converger.

![Algoritmo K-Means](../../docs/figures/06_kmeans.webp)

## 5. Tareas

En esta práctica aprendemos con **descriptores geométricos** (los de
`src/exercise_05/t02_feature_extraction.py`).

```bash
uv run python -m src.exercise_06.t01_unsupervised_classification --test all
uv run python -m src.exercise_06.t02_supervised_classification --test do_test_knn_1
```

| Ejercicio | Función | Qué hay que hacer |
|---|---|---|
| P06.01 | `do_test_kmeans` | Agrupar las figuras con K-Means; variar `number_of_clusters` |
| P06.02 | `do_test_kmeans_1` | Elegir descriptores que separen {cuadrados, círculos} de estrellas |
| P06.03 | `do_test_kmeans_2` | Normalizar e incluir el área; comparar con y sin normalizar |
| P06.04 | `do_test_knn` | Entrenar un kNN con dos imágenes etiquetadas; `X_train`, `y_train`, *one-hot* |
| P06.05 | `do_test_knn_1` | Imagen reescalada (cambio de dominio): normalizar con `MinMaxScaler`/`StandardScaler` |
| P06.06 | `do_test_knn_2` | Cambiar a `GaussianNB` u otro clasificador |

Guarda las figuras en `outs/exercise_06/`, responde en los bloques `Respuesta:` y sube los
cambios.
