# Practice 3 · Pixel-level operations and color thresholding

> **Goal:** learn about the intensity distribution of an image (its histogram) in order
> to enhance it, and turn grayscale or color images into binary images (thresholding).
>
> **Scripts:** `t01_histogram_operations.py` (P03.01–04),
> `t02_grayscale_thresholding.py` (P03.05–08), `t03_color_thresholding.py`
> (P03.09–13) · **Outputs:** `outs/exercise_03/`

## 1. Histogram operations

### 1.1 The histogram

The histogram $H(v)$ gives, for each possible intensity value $v$, **how many pixels** in
the image have that intensity. Dividing it by the total number of pixels yields the
probability density function:

$$p(v) = \frac{H(v)}{M \cdot N}$$

which gives the probability that a pixel has intensity $v$. An **underexposed** image
piles up pixels on the left (dark) and an **overexposed** one on the right (bright):

![Underexposed, correct and overexposed](../../docs/figures/03_exposicion_histograma.webp)

### 1.2 Histogram stretching

A **linear** transformation that maps the minimum and maximum of the image (or nearby
percentiles, to be robust to outliers) to the ends of the data type's range:

$$g(i,j) = \frac{f(i,j) - f_{\min}}{f_{\max} - f_{\min}}\,(g_{\max} - g_{\min}) + g_{\min}$$

This yields a wider range of intensities and better visualization (function
`stretch_histogram` in the script).

![Histogram stretching](../../docs/figures/03_estirado_histograma.webp)

### 1.3 Histogram equalization

Modifies the histogram so that the probability of each level is (approximately)
**constant**: the intensity distribution becomes uniform and visual information is easier
to discriminate. The transformation is the cumulative distribution function:

$$g(v) = (L-1)\sum_{k=0}^{v} p(k)$$

![Histogram equalization](../../docs/figures/03_ecualizado_histograma.webp)

### 1.4 Adaptive equalization (CLAHE)

If the image has different intensity distributions in different regions, global
equalization fails. **CLAHE** (*Contrast Limited Adaptive Histogram Equalization*)
equalizes region by region (limiting the contrast) and interpolates the result
(`skimage.exposure.equalize_adapthist`).

![CLAHE](../../docs/figures/03_clahe.webp)

## 2. Basic segmentation: thresholding

A **segmentation** task assigns each pixel to the class it belongs to. *Deep learning*
algorithms perform complex semantic segmentations:

![Semantic segmentation of a traffic scene](../../docs/figures/03_segmentacion_semantica.webp)

But many applications can be solved accurately by thresholding intensity or color:

| Original | Thresholded |
|:---:|:---:|
| ![](../../docs/figures/03_umbral_basico_original.webp) | ![](../../docs/figures/03_umbral_basico_mascara.webp) |

### 2.1 Manual threshold

Pixels above (or below) a threshold $T$ are set to white and the rest to zero:

$$b(i,j) = \begin{cases}1 & f(i,j) > T\\ 0 & \text{otherwise}\end{cases}$$

```python
binary_image = gray_image > threshold
```

### 2.2 Histogram-based threshold: Otsu

Small changes in illumination mean that a fixed threshold does not carry over to other
images. Some methods choose the optimal threshold by analyzing the histogram of each
image. The best known is **Otsu's method**: it looks for the threshold that **minimizes
the within-class variance** of the two resulting groups of pixels (equivalently, it
maximizes the between-class variance), i.e. it makes the histogram of each group as
homogeneous as possible:

$$T^* = \arg\min_T \; \omega_0(T)\,\sigma_0^2(T) + \omega_1(T)\,\sigma_1^2(T)$$

| X-ray | Otsu threshold |
|:---:|:---:|
| ![](../../docs/figures/03_otsu_radiografia.webp) | ![](../../docs/figures/03_otsu_radiografia_mascara.webp) |

### 2.3 Local (adaptive) threshold

If the background is not homogeneous, no single threshold works. With unevenly lit rice
grains, a global threshold fails to segment all the grains properly:

| Original | Global threshold |
|:---:|:---:|
| ![](../../docs/figures/03_arroz_original.webp) | ![](../../docs/figures/03_arroz_umbral_global.webp) |

There are two solutions: **subtract an estimate of the background** (morphology, practice
4) or compute a **local threshold** for each pixel from its neighborhood
(`skimage.filters.threshold_local`, parameters `block_size` and `offset`).

## 3. Color thresholding and color models

The previous methods also apply to multichannel images. The most common model is the
**RGB cube** (red, green, blue), used by electronic systems to capture and display color:

![RGB image, separate channels and color cube](../../docs/figures/03_rgb_canales_cubo.webp)

RGB **does not represent color perception well**: small variations in color or
illumination produce very different RGB values. That is why there are models based on
human perception.

### 3.1 HSV

It is represented as a cone or cylinder. Each color is defined by:

- **Hue (H)**: the color itself. It is an **angle** (0°–360°; 0–1 in `skimage`), so red
  lies at both ends.
- **Saturation (S)**: the amount of color; low saturation = gray.
- **Value/luminance (V)**: perceived brightness; high values = lighter colors. It can be
  approximated as the (weighted) mean of R, G and B.

| Hue | HSV cone |
|:---:|:---:|
| ![](../../docs/figures/03_tono_hsv.webp) | ![](../../docs/figures/03_cono_hsv.webp) |

HSV allows much more accurate thresholding than RGB because hue and saturation depend on
the color of the object and the light, not on the intensity reflected at each moment.

### 3.2 CIELab

Defined by the CIE to provide a model based on how the human visual system perceives
color, in which the perceptual difference between colors is easy to measure:

- **L**: luminance (black–white opponency).
- **a**: **green–red** opponency.
- **b**: **blue–yellow** opponency.

Just as with human ganglion cells, no object can be green and red at the same time, nor
blue and yellow at the same time. Moreover, the perceived difference between two colors
corresponds to the **Euclidean distance** in Lab, which is very useful for aesthetic
quality control:

$$\Delta E = \sqrt{(L_1-L_2)^2 + (a_1-a_2)^2 + (b_1-b_2)^2}$$

| L, a, b components | Projection onto a–b |
|:---:|:---:|
| ![](../../docs/figures/03_cielab_ejes.webp) | ![](../../docs/figures/03_cielab_ab.webp) |

## 4. Tasks

```bash
uv run python -m src.exercise_03.t01_histogram_operations --list
uv run python -m src.exercise_03.t02_grayscale_thresholding --test all
uv run python -m src.exercise_03.t03_color_thresholding --test do_test12
```

**`t01_histogram_operations.py`** — histogram, stretching, equalization and CLAHE.

| Exercise | What to do |
|---|---|
| P03.01 | Comment on the histogram distribution |
| P03.02 | Analyze stretching and equalization step by step |
| P03.03 | Repeat with `sudoku.jpg` and analyze CLAHE (`fig_test03_XXX.png`) |
| P03.04 | Repeat with a medical image of your choice (`fig_test04_XXX.png`) |

**`t02_grayscale_thresholding.py`** — manual, Otsu and local thresholds.

| Exercise | What to do |
|---|---|
| P03.05 | Manual threshold: effect of `th_value` |
| P03.06 | Otsu: how it chooses the threshold |
| P03.07 | Local threshold: `block_size`, `offset` and the `local_thresh` image |
| P03.08 | Segment the sudoku digits with the best method; pros and cons |

**`t03_color_thresholding.py`** — RGB, HSV and CIELab.

| Exercise | What to do |
|---|---|
| P03.09 | RGB channels: why do they appear in gray? |
| P03.10 | H channel on the red apple (hint: hue is an angle) |
| P03.11 | L, a, b channels |
| P03.12 | Combine thresholds with logical operations to segment the red apple |
| P03.13 | Segment a fruit from the still life in at least two color models |

Save the requested figures in `outs/exercise_03/`, answer in the `Answer:` blocks and
push your changes.
