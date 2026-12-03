# Practice 7 (optional / extension) · Color and texture descriptors

> **Extension practice:** covered only if the schedule allows it
> ([docs/calendar.md](../../docs/calendar.md)). It requires the theory from
> [practice 6](../exercise_06/readme_exercise.md) (descriptors, kNN, K-Means).
>
> **Goal:** segment an aerial image (Donostia–San Sebastián) into regions —water, beach,
> buildings, vegetation…— by describing each window by its **color** and **texture** and
> classifying it in an unsupervised and a supervised way.
>
> **Scripts:** `t01_feature_extraction_classification.py` (P07.01–03),
> `t02_feature_extraction_classification.py` (P07.04) · **Outputs:** `outs/exercise_07/`

## 1. From an image to a "descriptor image"

In practice 6 each **object** had a descriptor vector. Now we want to classify **regions**
of the image, so we compute one descriptor for each window of size `WINDOW_SIZE` shifted
with stride `STEP`. An $M\times N\times3$ image becomes an $M'\times N'\times K$
descriptor image:

$$M' \approx \frac{M - W}{s} + 1,\qquad N' \approx \frac{N - W}{s} + 1$$

where $W$ is the window size and $s$ the stride. Each "pixel" of that image is the vector
of $K$ features of one window; we apply K-Means or kNN to it just as before.

## 2. Color descriptor

Mean and standard deviation of each **CIELab** channel over the window (recall: in Lab the
Euclidean distance ≈ perceptual color difference):

$$\mu_c = \frac{1}{W^2}\sum_{(i,j)\in\Omega} f_c(i,j) \qquad
\sigma_c = \sqrt{\frac{1}{W^2}\sum_{(i,j)\in\Omega}\bigl(f_c(i,j)-\mu_c\bigr)^2},
\qquad c\in\{L,a,b\}$$

## 3. Texture descriptor: *Local Binary Patterns* (LBP)

For each pixel, its $P$ neighbors lying on a circle of radius $R$ are compared with the
center pixel $g_c$ to form a binary code:

$$\text{LBP}_{P,R} = \sum_{p=0}^{P-1} s(g_p - g_c)\,2^p,\qquad
s(x)=\begin{cases}1 & x\ge0\\0 & x<0\end{cases}$$

With the **uniform** variant (rotation invariant, `method="uniform"`), codes with at most
two 0↔1 transitions are grouped by their number of ones ($P+1$ values) and all the others
into a single label: there are $P+2$ possible codes. In the script, LBP is computed on
each R, G and B channel (as `uint8`), and the texture descriptor of each window is the
**normalized histogram** of those $P+2$ codes (`N_BINS_LBP = N_POINTS_LBP + 2` in the
script). LBP describes edges, corners, flat areas… and is robust to monotonic illumination
changes.

## 4. Normalization

Color and texture descriptors have different ranges; before computing distances they are
scaled (`StandardScaler`: $z = (x-\mu)/\sigma$) so that none of them dominates.

## 5. Tasks

```bash
uv run python -m src.exercise_07.t01_feature_extraction_classification --list
uv run python -m src.exercise_07.t01_feature_extraction_classification --test do_test_unsupervised
uv run python -m src.exercise_07.t02_feature_extraction_classification
```

| Exercise | Function | What to do |
|---|---|---|
| P07.01 | `do_test_descriptors` | Analyze each descriptor and the effect of `WINDOW_SIZE` and `STEP` |
| P07.02 | `do_test_unsupervised` | K-Means: vary the number of classes and descriptors (`use_color`, `use_texture`) |
| P07.03 | `do_test_supervised` | Interactive kNN: click points of each class with the mouse; analyze the confusions |
| P07.04 | `do_test_segment_class` | Segment **one** class by defining `ROIS_CLASS` and `ROIS_REST` |

> `do_test_supervised` needs an interactive window to click on (`ginput`); in
> non-interactive mode (tests, server) it is skipped. P07.04 does the same without a
> mouse, using rectangles defined in the code, so its results are reproducible.

Suggested steps for P07.04:

1. Choose `TARGET_CLASS` (forest, buildings, water, sand…).
2. In `ROIS_CLASS`, define rectangles `(row_start, row_end, col_start, col_end)` that
   contain only that class, and in `ROIS_REST` examples from the rest of the image (you
   can read coordinates by hovering the mouse over the matplotlib figure).
3. Start with color descriptors; then add texture and compare.
4. Train, segment and save `outs/exercise_07/fig_segmentation_<class>.png`.
5. Analyze false positives and false negatives.

Answer in the `Answer:` blocks and push your changes.
