# Practice 4 · Spatial filtering and morphological operations

> **Goal:** filter images by convolution to restore them, sharpen them and extract their
> edges, and use mathematical morphology to clean up binary images and estimate the
> background.
>
> **Scripts:** `t01_spatial_filtering.py` (P04.01–06), `t02_morphological_filtering.py`
> (P04.07–09) · **Outputs:** `outs/exercise_04/` · Duration: 2 sessions (P4 and P4b).

## 1. Spatial filtering

Spatial filtering is a basic tool in computer vision: restoration, denoising,
sharpening, edge detection, feature extraction…

Recall that an image is a **function** (usually two-dimensional) defined on a finite
rectangle, the **domain**, that takes values in a **range**:

$$f : [a,b]\times[c,d] \rightarrow [0, 255]$$

In a grayscale image the response is a scalar, $f(x,y) = v$; in a color image it is a
three-channel vector:

$$f(x,y) = \begin{bmatrix} r(x,y) \\ g(x,y) \\ b(x,y) \end{bmatrix}$$

### 1.1 Noise

Real images are noisy; the most common types are **Gaussian** noise (additive, on every
pixel) and **impulse or "salt-and-pepper"** noise (isolated white or black pixels). The
`add_noise_to_image()` function in the script adds these kinds of noise to an image.

![Original, salt and pepper, impulse and Gaussian](../../docs/figures/04_tipos_ruido.webp)

### 1.2 Image convolution

Convolution filters an image $f$ with a filter (kernel) $h$ of size
$(2M+1)\times(2N+1)$, much smaller than the image. Each pixel of the resulting image $F$
is the sum of the neighboring pixels multiplied by the weights of the filter centered at
that point:

$$F(y,x) = \sum_{i=-M}^{M}\sum_{j=-N}^{N} f(y+i,\,x+j)\cdot h(i,j)$$

> Strictly speaking this is a **correlation**; convolution flips the kernel
> ($h(-i,-j)$). For symmetric kernels both are the same.

Step by step for a $3\times3$ mean filter ($h = \tfrac19\mathbf{1}_{3\times3}$):

![Convolution step by step](../../docs/figures/04_convolucion_paso_a_paso.webp)
![Convolution result](../../docs/figures/04_convolucion_resultado.webp)

Choosing other weights gives a different response: smoothing, sharpening or edge
detection.

### 1.3 Linear smoothing filters

- **Mean:** all neighbors contribute equally, regardless of distance.
- **Gaussian:** farther neighbors contribute less:
  $h(i,j) \propto e^{-\frac{i^2+j^2}{2\sigma^2}}$.

![Mean filter versus Gaussian filter](../../docs/figures/04_media_vs_gaussiano.webp)

> Smoothing kernels are normalized so that their weights **sum to 1**, which preserves the
> mean intensity of the image.

### 1.4 Non-linear smoothing filters: median

With **salt-and-pepper** noise, linear filters do not smooth well: they "spread" the
faulty pixel over its neighbors. The **median filter** replaces each pixel with the median
of its neighborhood, removing the noise while altering the image less (it preserves
edges).

![Mean filter versus median](../../docs/figures/04_media_vs_mediana.webp)

### 1.5 Sharpening filters (*unsharp masking*)

Combining Gaussian filters extracts the **details** (high frequencies), which are then
added back to re-emphasize the image:

$$I_{\text{sharpened}} = I + k\,\bigl(I - G_\sigma * I\bigr)$$

![Sharpening: original, smoothed, detail and sharpened](../../docs/figures/04_realce.webp)

### 1.6 Edge filters: gradient and Sobel

The gradient of an image is the vector of partial derivatives:

$$\nabla f(x,y) = \begin{bmatrix} G_x \\ G_y \end{bmatrix}
= \begin{bmatrix} \dfrac{\partial f}{\partial x} \\[4pt] \dfrac{\partial f}{\partial y} \end{bmatrix}
\qquad
G_x \approx \frac{f(x+\Delta x) - f(x-\Delta x)}{2\,\Delta x}, \quad
G_y \approx \frac{f(y+\Delta y) - f(y-\Delta y)}{2\,\Delta y}$$

That is, the difference between the next and the previous pixel. To reduce noise, the
**Sobel filter** is used, which weights the neighborhood:

$$G_x = \begin{bmatrix} -1 & 0 & 1 \\ -2 & 0 & 2 \\ -1 & 0 & 1 \end{bmatrix}
\qquad
G_y = \begin{bmatrix} -1 & -2 & -1 \\ 0 & 0 & 0 \\ 1 & 2 & 1 \end{bmatrix}$$

From $G_x$ and $G_y$ we compute the **magnitude** and **angle** of the gradient:

$$|G| = \sqrt{G_x^2 + G_y^2} \qquad \phi(x,y) = \arctan\frac{G_y}{G_x}$$

(in code use `np.arctan2(gy, gx)`, which resolves the quadrant).

![Horizontal gradient, vertical gradient, magnitude and angle](../../docs/figures/04_gradiente.webp)

More elaborate detectors: **Canny** (gradient + non-maximum suppression + hysteresis with
two thresholds) and **Frangi** (enhances tubular structures such as vessels or cracks
using the Hessian matrix at several scales).

## 2. Morphological operations

These are **non-linear** filters applied mainly to binary images. Given a binary image
$A$ and a **structuring element** $B$, set operations are defined.

![Object A and structuring element B](../../docs/figures/04_morf_objeto.webp)

### 2.1 Dilation $A \oplus B$

The structuring element slides over the image; whenever it overlaps any white pixel, the
center pixel is set to 1. Analogy: a **paintbrush** that adds layers of paint, so the
object grows.

![Dilation concept](../../docs/figures/04_morf_dilatacion_concepto.webp)

| Original | Dilation |
|:---:|:---:|
| ![](../../docs/figures/04_morf_original.webp) | ![](../../docs/figures/04_morf_dilatacion_ejemplo.webp) |

### 2.2 Erosion $A \ominus B$

The center pixel stays at 1 only if **all** the elements of the structuring element
coincide with ones in the object; otherwise it is set to 0. Analogy: **sandpaper** that
removes layers, so the object shrinks.

![Erosion concept](../../docs/figures/04_morf_erosion_concepto.webp)

| Original | Erosion |
|:---:|:---:|
| ![](../../docs/figures/04_morf_original.webp) | ![](../../docs/figures/04_morf_erosion_ejemplo.webp) |

### 2.3 Opening and closing

- **Opening** $A \circ B = (A \ominus B) \oplus B$: erosion followed by dilation. It keeps
  the size of the object but **separates** regions joined by thin isthmuses and removes
  small objects.
- **Closing** $A \bullet B = (A \oplus B) \ominus B$: dilation followed by erosion. It
  keeps the size but **joins** nearby objects and **fills** small holes.

![Opening and closing concept](../../docs/figures/04_morf_apertura_cierre_concepto.webp)

| Original | Opening | Closing |
|:---:|:---:|:---:|
| ![](../../docs/figures/04_morf_original.webp) | ![](../../docs/figures/04_morf_apertura_ejemplo.webp) | ![](../../docs/figures/04_morf_cierre_ejemplo.webp) |

### 2.4 Grayscale morphology

- **Dilation** = **maximum** filter (each pixel takes the maximum of its neighborhood).
- **Erosion** = **minimum** filter.
- **Opening**: removes **bright peaks** smaller than the structuring element.
- **Closing**: removes **dark valleys** smaller than the structuring element.

![Grayscale opening and closing](../../docs/figures/04_morf_gris_concepto.webp)

Results on binary (top) and grayscale (bottom) images:

![Erosion and dilation on binary and grayscale images](../../docs/figures/04_morf_erosion_dilatacion_ejemplo.webp)
![Opening and closing on binary and grayscale images](../../docs/figures/04_morf_apertura_cierre_ejemplo.webp)

> **Practice trick:** a **grayscale closing** with a structuring element larger than the
> sudoku digits removes them and leaves only the **background** (the illumination).
> Dividing or subtracting the image by that background corrects uneven illumination
> before thresholding. You will reuse this with the rice grains in practice 5.

In `skimage.morphology`: `erosion`, `dilation`, `opening`, `closing` (they work for binary
and grayscale images) and the structuring elements `footprint_rectangle((height, width))`,
`disk(r)`, `diamond(r)`…

## 3. Tasks

```bash
uv run python -m src.exercise_04.t01_spatial_filtering --list
uv run python -m src.exercise_04.t01_spatial_filtering --test do_test_image_gradient
uv run python -m src.exercise_04.t02_morphological_filtering --test all
```

**`t01_spatial_filtering.py`** — restore a noisy image, sharpen it and extract edges.

| Exercise | Function | What to do |
|---|---|---|
| P04.01 | `do_test_linear_filter_effects` | Effect of filters A, B and C; normalization |
| P04.02 | `do_test_image_restoration` | Restore the noisy butterfly (Gaussian vs median) |
| P04.03 | `do_test_image_sharpening` | Sharpen a blurred image |
| P04.04 | `do_test_image_gradient` | Sobel: $G_x$, $G_y$, magnitude and angle |
| P04.05 | `do_test_canny` | Canny and its parameters |
| P04.06 | `do_test_frangi` | Frangi and its parameters |

**`t02_morphological_filtering.py`** — morphological techniques for filtering.

| Exercise | Function | What to do |
|---|---|---|
| P04.07 | `do_test_binary_morphology_filter_1` | Erosion, dilation, opening and closing with three structuring elements |
| P04.08 | `do_test_gray_morphology` | Estimate the background with a closing and correct the illumination |
| P04.09 | `do_test_binary_morphology_filter_2` | Chain of filters to keep only the digits and the grid |

Save the figures in `outs/exercise_04/`, answer in the `Answer:` blocks and push your
changes.
