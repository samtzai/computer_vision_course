# Practice 5 · Binary image analysis

> **Goal:** separate the objects in a binary image (connected-component labeling),
> measure their geometric properties and build descriptors that we will use for
> classification.
>
> **Scripts:** `t01_connectivity.py` (P05.01–04), `t02_feature_extraction.py`
> (P05.05–06) · **Outputs:** `outs/exercise_05/`

## 1. Connectivity and labeling

After a suitable segmentation, a binary image contains objects of interest (white pixels)
on a background (black pixels). But the binary image does **not** let us analyze each
object separately to extract its **geometric** features (size, perimeter, number of
holes, eccentricity…) or its **appearance** in the original image (color, texture…).

**Labeling** assigns an integer to the pixels of each object: the image then contains, at
each pixel, the number of the object it belongs to (0 = background). In `skimage` this is
done with `skimage.measure.label`.

![Binary image and labeled image](../../docs/figures/05_objetos_etiquetados.webp)

The algorithm assigns the same number to **connected** pixels. There are two criteria:

- **4-connectivity** (`connectivity=1`): only horizontal and vertical neighbors.
- **8-connectivity** (`connectivity=2`): diagonals as well.

$$N_4(i,j) = \{(i\pm1,j),\,(i,j\pm1)\} \qquad N_8(i,j) = N_4(i,j)\cup\{(i\pm1,j\pm1)\}$$

![4- and 8-connectivity](../../docs/figures/05_conectividad_4_8.webp)

In the example, 8-connectivity yields **a single object**, and 4-connectivity yields
**three**:

![Labeling result](../../docs/figures/05_etiquetado_resultado.webp)

## 2. *Blob* filtering and analysis

Once labeled, each object (*blob*) is analyzed separately:

![Coin labeling](../../docs/figures/05_monedas_etiquetadas.webp)

`skimage.measure.regionprops(label_image)` returns, for each object:

| Property (`skimage` ≥ 0.26) | Description |
|---|---|
| `area` | Number of pixels in the object |
| `bbox` | Bounding box `(min_row, min_col, max_row, max_col)` |
| `area_bbox` | Area of the bounding box |
| `centroid` | Center of the object |
| `area_convex` | Area of the equivalent convex object |
| `image_convex` | Image of the convex hull |
| `eccentricity` | Eccentricity of the equivalent ellipse (0 = circle, →1 = elongated) |
| `equivalent_diameter_area` | Diameter of a circle with the same area |
| `euler_number` | No. of objects − no. of holes |
| `extent` | Fraction of the bounding box occupied by the object: `area / area_bbox` |
| `label` | Label of the object; its mask is `label_image == label` |
| `axis_major_length` | Length of the major axis of the equivalent ellipse |
| `axis_minor_length` | Length of the minor axis of the equivalent ellipse |
| `orientation` | Angle of the equivalent ellipse |
| `perimeter` | Perimeter |
| `solidity` | `area / area_convex` |

> The old names (`major_axis_length`, `bbox_area`, `convex_area`…) are deprecated in
> recent `scikit-image`; use the ones in the table.

This information lets us iterate over the objects extracting geometric information:
filtering out those that are too small (noise) or touch the border
(`skimage.segmentation.clear_border`), counting, measuring…

A **descriptor** is a vector of numbers that describes an object. For example, with
`extract_descriptors()` (`t02_feature_extraction.py`) each geometric shape is described by
`[area, extent, solidity, eccentricity]`; we will reuse it in practice 6 for
classification.

## 3. Tasks

```bash
uv run python -m src.exercise_05.t01_connectivity --list
uv run python -m src.exercise_05.t01_connectivity --test do_test_image_rice_grains
uv run python -m src.exercise_05.t02_feature_extraction --test all
```

**`t01_connectivity.py`** — segment images containing objects and measure their geometric
features.

| Exercise | Function | What to do |
|---|---|---|
| P05.01 | `do_test_image_connectivity_coins` | `label`, `regionprops`, `clear_border`, area filtering |
| P05.02 | `do_test_image_connectivity_ellipse` | `centroid`, `orientation`, axes and `bbox` |
| P05.03 | `do_test_image_rice_grains` | Quality control for a rice packaging machine: area and length (mean and standard deviation) |
| P05.04 | `do_test_image_chickpeas` | Chickpeas and noodles: measure only the chickpeas |

Suggested steps for P05.03:

1. Correct the uneven illumination (grayscale opening to estimate the background, or a
   local threshold; practices 3 and 4).
2. Threshold and clean the mask with binary morphology.
3. Label, and remove small objects and those touching the border.
4. Use `regionprops` to measure `area` and `axis_major_length`; draw the `bbox` of each
   grain.
5. Compute the mean and standard deviation: $\bar x = \tfrac1n\sum x_k$,
   $s = \sqrt{\tfrac{1}{n-1}\sum (x_k-\bar x)^2}$.

**`t02_feature_extraction.py`** — discriminative descriptors for geometric shapes.

| Exercise | Function | What to do |
|---|---|---|
| P05.05 | `do_test_image_shapes` | Analyze what each descriptor measures and which ones separate the stars |
| P05.06 | `do_test_image_shapes_2` | Red box around the stars and green box around circles and squares |

Save the figures in `outs/exercise_05/`, answer in the `Answer:` blocks and push your
changes.
