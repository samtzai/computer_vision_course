# Practice 1 · Environment setup and introduction to Python

> **Goal:** get the working environment ready (Git + VS Code + uv + Python), understand
> the repository layout and make your first *commit* with a figure of your own.
>
> **Scripts:** `t00_welcome2python.py`, `t01_load_image.py`, `t01_student_template.py`
> · **Outputs:** `outs/exercise_01/`

## 1. Introduction: what is computer vision?

Computer vision is the discipline that makes it possible to **acquire, process, analyze
and interpret** signals with a spatially ordered structure: black-and-white or color
images from phones and cameras, medical images (MRI, X-rays), multispectral or
radio-frequency images from satellites and telescopes, and so on.

As early as the beginning of the 1990s, these techniques made it possible to automate
countless industrial quality-control tasks in controlled environments:

| Wood volume | Battery filling | Screw threading |
|:---:|:---:|:---:|
| ![](../../docs/figures/01_app_1990_madera.webp) | ![](../../docs/figures/01_app_1990_baterias.webp) | ![](../../docs/figures/01_app_1990_tornillos.webp) |

*Computer vision applications from the early 1990s. Source: Tecnalia Research & Innovation.*

As computing power has grown, so have the number and complexity of applications. Today
there are systems that reason more accurately than a human expert (for example in
radiological imaging) or that enable autonomous driving:

| Plant diseases | Optical biopsy (MPT) | Steel composition (hyperspectral) |
|:---:|:---:|:---:|
| ![](../../docs/figures/01_app_2018_plantas.webp) | ![](../../docs/figures/01_app_2018_biopsia_optica.webp) | ![](../../docs/figures/01_app_2018_acero.webp) |

*Applications developed in 2018. Source: Tecnalia Research & Innovation.*

Today computer vision goes hand in hand with artificial intelligence. There are libraries
that abstract away the underlying mathematics, but **knowing the fundamentals is
essential** to create new models and applications.

### Learning objectives

1. **Basic computer vision techniques**: *operate* (open, save, copy), *enhance*
   (restore, denoise, improve visualization), *describe* (represent an image by its
   color, shape and texture) and *classify* (map those features to a class with a simple
   classifier).
2. **Python**, the leading language for scientific programming, AI and computer vision.
3. **Version control with Git**: nowadays all software is developed with version control
   systems; here we will also use it to submit the practicals.

### Why Python and not an industrial library?

There are industrial libraries (MVTec Halcon, LabVIEW…) that let you build complex
applications quickly, but they hide the internal logic: you end up chaining functions
without understanding what lies underneath. In these practicals we want you to **develop
your own algorithms** transparently, relying on `numpy` (numerical computing), `scipy`
(scientific computing) and `scikit-image` (image analysis).

| Library | Language | Scientific prog. | Rapid prototyping | Cost | Power | Industrial deployment | Web deployment |
|---|---|:-:|:-:|:-:|:-:|:-:|:-:|
| scikit-image | Python | 10 | 9 | 10 | 8 | 4 | 9 |
| scikit-learn | Python | 10 | 9 | 10 | 8 | 4 | 9 |
| PyTorch | Python | 10 | 9 | 10 | 8 | 4 | 9 |
| MATLAB | MATLAB | 8 | 9 | 3 | 8 | 6 | 5 |
| Halcon | C++ | 6 | 7 | 6 | 8 | 10 | 4 |
| LabVIEW | LabVIEW | 6 | 8 | 8 | 6 | 10 | 5 |
| OpenCV | C++/Python | 8 | 7 | 10 | 8 | 7 | 5 |

*Indicative rating (0–10) by the instructors.*

### Libraries we will use

| Library | Use |
|---|---|
| [numpy](https://numpy.org/) | Matrix handling (images are matrices) |
| [scipy](https://scipy.org/) | Scientific computing (convolutions, `ndimage`…) |
| [scikit-image](https://scikit-image.org/) | Image processing |
| [scikit-learn](https://scikit-learn.org/) | Machine learning |
| [PyTorch](https://pytorch.org/) | *Deep learning* (practice 8) |
| [matplotlib](https://matplotlib.org/) | Visualization |
| [OpenCV](https://opencv.org/) | Not used in the practicals, but a very powerful vision library (already installed as `opencv-python-headless`) |

These libraries evolve quickly, so an exhaustive tutorial makes little sense: check their
online documentation. A summary of the `scikit-image` submodules is given at the end of
this document.

## 2. Environment setup

You need **Git**, **VS Code** (with the *Python* and *Ruff* extensions) and **uv** (a
Python and dependency manager that installs the right Python version by itself).
Step-by-step instructions for macOS, Linux and Windows are in the
[repository README](../../README.md#installation).

### Accessing the practicals project (GitHub Classroom)

1. Open the GitHub Classroom assignment link that you will find on eGela.
2. Link your GitHub account to your name in the student roster.
3. Create or join a **team (at most 3 people)**, which must match your lab group for the
   course. Name it `SSPP_<year>_GRUPO_XX` (for example `SSPP_2526_GRUPO_07`), where `XX`
   is your group number on eGela.
4. GitHub will create your repository from this template.

### Cloning the repository from VS Code

1. In VS Code: `Ctrl/Cmd+Shift+P` → **Git: Clone** (or *Clone Git Repository…* on the
   welcome screen).
2. Paste the URL of **your team's** repository (green *Code* button on github.com).
3. Choose the destination folder and open the project.
4. Run `make install` (or `make.bat install` on Windows, or `uv sync`) and select the
   `.venv` interpreter (`Ctrl/Cmd+Shift+P` → *Python: Select Interpreter*).

## 3. Practice 1 tasks

1. **P01.01** — Run `t00_welcome2python.py`, understand each block and **debug it step by
   step** in VS Code (set a breakpoint with `F9` and step with `F10`/`F11`; the
   *Python: current exercise* configuration in `.vscode/launch.json` runs the open file).
   ```bash
   uv run python -m src.exercise_01.t00_welcome2python
   ```
2. **P01.02** — Run `t01_load_image.py`. Open `src/utils/io.py` and `src/utils/viz.py`
   and find the loading, saving and display functions we will use throughout the course.
3. **P01.03** — Modify `t01_student_template.py` so that it:
   - loads any other image from `data/` and displays it;
   - prints the value of the pixel at **row = 30, column = 50**;
   - shows the image with your names and the pixel value in the title;
   - saves the figure to `outs/exercise_01/test_figure.png`.
4. Answer in each `Answer:` block of the code and **push your changes** (see below).

## 4. Updating the code repository

- **Push changes** (*commit* + *push*): in the VS Code *Source Control* view, select the
  modified files (`src/` and `outs/`), write a message and click **Commit & Push** (or
  *Sync Changes*). Visit your repository's web page and check that it has changed.
- **Pull changes** (*pull*): if you work from several computers or a teammate has pushed
  code, update first with **Pull**. Git keeps track of every version and lets several
  people work on the same code.

From the terminal this is equivalent to:

```bash
git pull
git add src outs
git commit -m "feat(p1): template with test figure"
git push
```

> **Note:** committing binary files to Git is neither common nor recommended (tools such
> as [DVC](https://dvc.org/) exist for that). Here we make an exception and commit the
> images and figures in `outs/`.

## 5. Evaluation and submission

There is no lab report: **the evaluation is based on the repository itself** (details in
[docs/evaluation.md](../../docs/evaluation.md)).

- **Source code**: complete the templates and comment what each block does.
- **Answers**: every `TODO:` in the code has an `Answer:` block below it where you write
  your answer.
- **Outputs**: the requested figures are saved in `outs/exercise_XX/` and committed to
  Git.
- To formalize the submission, upload a `.zip` with the code to **eGela**; grading is
  done from **GitHub**.

## Appendix: scikit-image submodules

| Submodule | Use |
|---|---|
| `skimage.color` | Conversion between color spaces |
| `skimage.data` | Sample images |
| `skimage.draw` | Drawing shapes |
| `skimage.exposure` | Intensity, histogram, equalization |
| `skimage.feature` | Feature detection and extraction |
| `skimage.filters` | Sharpening, edge detection, thresholding |
| `skimage.graph` | Graph operations |
| `skimage.io` | Input/output |
| `skimage.measure` | Connectivity analysis, `regionprops` |
| `skimage.morphology` | Dilation, erosion… |
| `skimage.restoration` | Deconvolution, denoising |
| `skimage.segmentation` | Segmentation |
| `skimage.transform` | Geometric transformations |

### Other useful Python libraries

| Library | Use |
|---|---|
| NumPy | Matrix operations; the foundation of everything else |
| SciPy | Numerical and scientific capabilities on top of NumPy |
| pandas | Handling tabular *datasets* |
| joblib | Parallelization |
| Pillow (PIL) | Reading/writing images |
| matplotlib | Visualization |
| OpenCV | High-level vision algorithms |
| PyTorch | *Deep learning* |
| Open3D / PCL | 3D point clouds (vision in robotics) |
