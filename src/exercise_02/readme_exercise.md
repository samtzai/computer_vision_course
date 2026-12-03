# Practice 2 · Basic image operations

> **Goal:** understand that an image is a NumPy matrix and operate on it: data types,
> channels, *slicing*, arithmetic and masks.
>
> **Scripts:** `t01_basic_operations.py` (P02.01–P02.09), `t02_template.py`
> (P02.10–P02.13, Sesame Street assignment) · **Outputs:** `outs/exercise_02/`

## 1. The image as a function and as a matrix

A grayscale image is defined as a two-dimensional function $f(i, j)$, where $i$ and $j$
are the spatial coordinates (**row, column**) and the value of $f$ at each coordinate is
the **gray level** at that point. The origin $(0, 0)$ is at the top-left corner.

![Image coordinates](../../docs/figures/02_coordenadas_imagen.webp)

- The **size** of the matrix depends on the spatial resolution ($M \times N$ pixels).
- The **data type** of each element depends on the intensity resolution.
- A grayscale image has **one plane**; a color image has **three** (RGB, HSV…); a
  multispectral image has **several**.

![Grayscale (1 channel) versus color (3 channels)](../../docs/figures/02_gris_vs_color.webp)

With `numpy.ndarray` working with them is very simple: a grayscale image has
`shape == (M, N)` and a color image `shape == (M, N, 3)`.

## 2. Image data type

| `dtype` | Usual range | Comment |
|---|---|---|
| `uint8` | 0 … 255 | 0 = black, 255 = white |
| `float` | 0.0 … 1.0 | normalized real numbers |
| `bool` | `False` / `True` | binary images (masks) |

The data type matters: when operating, some types **saturate or overflow** (for example,
when adding two `uint8` images) and information is lost. Use `astype` to change the type:

```python
my_matrix_uint8 = my_matrix.astype("uint8")
my_matrix_float = my_matrix.astype("float")
# from uint8 (0-255) to float (0-1):
image_float = image_uint8.astype("float") / 255.0
```

`skimage.util.img_as_float` / `img_as_ubyte` perform this conversion safely.

## 3. Basic operations

- **Arithmetic:** addition, subtraction, multiplication, division, power, transpose,
  matrix product…
- **Logical:** `&` (and), `|` (or), `^` (xor), `~` (not).
- **Relational:** `>`, `<`, `==`, `!=` (they return `bool` images).

## 4. The `:` operator (*slicing*)

The `:` operator extracts sub-arrays. Used alone in one dimension it means "all the
elements". For an RGB image `img` of size $100 \times 100 \times 3$:

| Operation | Code |
|---|---|
| RGB pixel at $(i, j)$ | `pixel = img[i, j, :]` |
| Red channel of column $j$ | `column = img[:, j, 0]` |
| Whole red channel | `channel_r = img[:, :, 0]` |
| Sub-image (ROI) | `roi = img[i1:i2, j1:j2, :]` |

![Accessing a subset of the array](../../docs/figures/02_slicing.webp)

> Remember: the end index is **not** included (`i1:i2` goes from `i1` to `i2-1`), and
> *slicing* also works for **assignment**: `img[:, :, 1] = 0` zeroes the green channel.

## 5. Tasks

### 5.1 `t01_basic_operations.py`

```bash
uv run python -m src.exercise_02.t01_basic_operations --list        # list of exercises
uv run python -m src.exercise_02.t01_basic_operations --test do_test04
uv run python -m src.exercise_02.t01_basic_operations --test all
```

Before you start, choose a color image and put its path in `STUDENT_CHOSEN_FILE`.

| Exercise | Function | What to do |
|---|---|---|
| P02.01 | `do_test01` | Comment the code; `shape`, `size` and `dtype` |
| P02.02 | `do_test02` | Comment the code (reading several images) |
| P02.03 | `do_test03` | Image size and type; size in the title; save figures |
| P02.04 | `do_test04` | Zero out a channel with *slicing* |
| P02.05 | `do_test05` | Crop an ROI (`[15:350, 180:480, :]`) |
| P02.06 | `do_test06` | Replace an ROI with its grayscale version |
| P02.07 | `do_test07` | Swap the statue for the diver (`fig_test07_recon.png`) |
| P02.08 | `do_test08` | Image addition, saturation and data type |
| P02.09 | `do_test09` | Masks and thresholds (`fig_test09_mask.png`) |

### 5.2 `t02_template.py`: Sesame Street assignment

```bash
uv run python -m src.exercise_02.t02_template
```

1. **P02.10** — Open `data/color/barrio_sesamo.jpg`, extract the three R, G and B
   channels and plot them separately. Analyze the relationship between the grayscale
   image of each channel and its color counterpart.
2. **P02.11** — Set all channels but one to zero and plot the result (three
   combinations).
3. **P02.12** — Using *slicing*, extract the faces of **Coco (Grover), Epi (Ernie), Blas
   (Bert) and Triki (Cookie Monster)** and display each one in a *subplot*.
4. **P02.13** — Espinete (`data/color/espinete.jpg`, a character from the Spanish version
   of the show) is missing from the group photo: add him using *slicing*.
   - **Bonus:** when pasted, he appears inside a white box that covers other characters.
     Copy him without the white background:
     - a) with `for` loops and pixel-by-pixel conditionals (slower), copying only the
       non-white colors, or
     - b) by combining arithmetic and logical operations: compute the binary mask of
       Espinete's non-white pixels, multiply it by his image and add it to the group
       image (with *slicing*) after zeroing that area.

Write your answers in the `Answer:` blocks and push `src/` and `outs/exercise_02/`.
