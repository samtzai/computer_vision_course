# Perception Systems · Computer Vision Practicals

Practical sessions on classical computer vision for the **Perception Systems** course
(*Sistemas de Percepción*, Master's in Control, Automation and Robotics Engineering,
UPV/EHU).

Developed by [Artzai Picón](https://github.com/samtzai) and Eloy Irigoyen.

> **There is no separate lab notebook or report.** All the material lives in this
> repository: the theory and the steps of each practice in its `readme_exercise.md`, the
> exercises in the `.py` scripts, and your answers in the `Answer:` blocks of the code
> itself.

## Contents

| Practice | Folder | Theory and tasks | Topics |
|---|---|---|---|
| P1 | [`src/exercise_01`](src/exercise_01) | [readme](src/exercise_01/readme_exercise.md) | Environment (Git, VS Code, uv), Python, loading and saving images |
| P2 | [`src/exercise_02`](src/exercise_02) | [readme](src/exercise_02/readme_exercise.md) | The image as a matrix: data types, channels, *slicing*, masks |
| P3 | [`src/exercise_03`](src/exercise_03) | [readme](src/exercise_03/readme_exercise.md) | Histogram, equalization, CLAHE, grayscale thresholding (Otsu, local) and color thresholding (RGB, HSV, Lab) |
| P4 | [`src/exercise_04`](src/exercise_04) | [readme](src/exercise_04/readme_exercise.md) | Convolution, smoothing, sharpening, gradient (Sobel, Canny, Frangi), morphology |
| P5 | [`src/exercise_05`](src/exercise_05) | [readme](src/exercise_05/readme_exercise.md) | Connectivity, labeling, `regionprops`, geometric descriptors |
| P6 *(optional)* | [`src/exercise_06`](src/exercise_06) | [readme](src/exercise_06/readme_exercise.md) | *Machine learning*: K-Means and kNN with geometric descriptors |
| P7 *(optional)* | [`src/exercise_07`](src/exercise_07) | [readme](src/exercise_07/readme_exercise.md) | Color (Lab) and texture (LBP) descriptors; aerial image segmentation |
| P8 | [`src/exercise_08`](src/exercise_08) | [readme](src/exercise_08/readme_exercise.md) | *Deep learning* with PyTorch: a CNN on CIFAR-10 |

Practices **P6 and P7 are extension material**: they are covered only if the course
schedule allows it. Dates are in [docs/calendar.md](docs/calendar.md) and submission
criteria in [docs/evaluation.md](docs/evaluation.md).

### Repository layout

```text
src/
  exercise_01 … exercise_08/   # one script per block of exercises + readme_exercise.md
  utils/                       # paths.py (paths), io.py (load/save), viz.py (figures), cli.py (--test)
data/                          # input images for the practices
outs/exercise_XX/              # your output figures (COMMITTED to Git: they are part of the submission)
docs/                          # evaluation, calendar and theory figures
tests/                         # automated tests (pytest)
```

## Installation

Follow this section if you are installing the tools on your own computer. In the
university lab this is already done: skip to [Open the repository in VS Code](#open-the-repository-in-vs-code).

### Install the applications

#### macOS
1. Install [Visual Studio Code](https://code.visualstudio.com/download).
2. Install Git (it ships with the *Xcode Command Line Tools*):
   ```bash
   xcode-select --install
   ```
3. Install the Python manager `uv`:
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
   Close and reopen the terminal so that `uv` is on your `PATH`.

#### Linux
1. Install [Visual Studio Code](https://code.visualstudio.com/download) and Git
   (`sudo apt install git make` on Debian/Ubuntu).
2. Install `uv`:
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

#### Windows
1. Install [Visual Studio Code](https://code.visualstudio.com/download) and
   [Git for Windows](https://git-scm.com/downloads/win).
2. Install `uv` from PowerShell:
   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```
   Restart the terminal or add `uv` to the `PATH` of the current session:
   ```powershell
   $env:Path += ";$env:USERPROFILE\.local\bin"
   ```

There is no need to install Python by hand: `uv` downloads the version pinned in
`.python-version` (3.12).

### Configure Windows policies

1. Open PowerShell **as administrator**.
2. Enable long paths:
   ```powershell
   New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name "LongPathsEnabled" -Value 1 -PropertyType DWORD -Force
   ```
3. Allow scripts to run for your user (required to activate the environment):
   ```powershell
   Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
   ```

## Set up the development environment

1. Open VS Code and install the **Python**, **Python Debugger** and **Ruff** extensions
   (also recommended: *Git Graph* and *Markdown Preview Mermaid Support*). VS Code will
   suggest them when you open the repository (`.vscode/extensions.json`).
2. Configure Git (in a VS Code terminal: *Terminal → New Terminal*):
   ```bash
   git config --global user.name "Your Name"
   git config --global user.email "you@email.com"
   git config --global pull.rebase false
   git config --global pull.ff false
   ```
   Or with the `git-config` target:
   ```bash
   make git-config GIT_NAME="Your Name" GIT_EMAIL="you@email.com"   # macOS / Linux
   make.bat git-config "Your Name" "you@email.com"                  # Windows
   ```

## Open the repository in VS Code

1. Accept the **GitHub Classroom** assignment (link on eGela) and create or join your
   team (see [docs/evaluation.md](docs/evaluation.md)). GitHub will create your repository.
2. In VS Code open the command palette (`Ctrl+Shift+P` / `Cmd+Shift+P`), type
   **Git: Clone**, choose *Clone from GitHub* and select **your team's** repository.
3. Choose a destination folder with a short path (e.g. `C:\sspp_practicals`) and open it
   (*File → Open Folder…*).

## Create the environment

In a VS Code terminal, at the repository root:

```bash
uv sync              # or: make install  /  make.bat install
```

Activate the environment (optional if you always use `uv run`):

- macOS / Linux:
  ```bash
  source .venv/bin/activate
  ```
- Windows (PowerShell):
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```

In VS Code select the environment's interpreter: `Ctrl+Shift+P` → **Python: Select
Interpreter** → `.venv`.

> The first installation downloads PyTorch (practice 8) and may take a few minutes.

## Run and debug the exercises

Each script runs **as a module from the repository root**:

```bash
uv run python -m src.exercise_03.t01_histogram_operations --list         # list the exercises
uv run python -m src.exercise_03.t01_histogram_operations                # run the default ones
uv run python -m src.exercise_03.t01_histogram_operations --test do_test02
uv run python -m src.exercise_03.t01_histogram_operations --test all
```

In VS Code:

1. Open the exercise script.
2. Go to *Run and Debug* (`Ctrl+Shift+D`) and choose **Python: current exercise** (or
   **Python: current exercise (choose --test)** to pick which exercise to run).
3. Set breakpoints (`F9`) and press `F5`; step with `F10` / `F11`.

Paths to the data and outputs are always resolved from `src/utils/paths.py`
(`data_path(...)` and `output_dir(...)`), so they do not depend on the folder you run
from.

## How to answer and submit

1. In each script, below every `TODO:` there is an `Answer:` block. Write your answer
   there (and fill in *Group* and *Members* in the file header).
2. Complete the requested code and comment what each block does.
3. Save the requested figures in `outs/exercise_XX/` (the scripts already do this).
4. Push your changes to GitHub (*commit* + *push*):
   ```bash
   git add src outs
   git commit -m "feat(p3): color thresholding"
   git push
   ```
5. To formalize the submission, upload a `.zip` of the repository to **eGela**. Grading
   is done on **GitHub**.

## Checks (optional)

```bash
make test      # pytest without windows (MPLBACKEND=Agg)   ·  Windows: make.bat test
make lint      # ruff check
make format    # ruff format
```

## License

See [LICENSE](LICENSE).
