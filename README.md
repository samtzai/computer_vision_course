# Sistemas de Percepción · Prácticas de visión por computador

Repositorio de prácticas de visión por computador clásica de la asignatura **Sistemas de
Percepción** (Máster de Ingeniería de Control, Automatización y Robótica, UPV/EHU).

Desarrollado por [Artzai Picón](https://github.com/samtzai) y Eloy Irigoyen.

> **No hay cuaderno de prácticas ni informe aparte.** Todo el material está en este
> repositorio: la teoría y los pasos de cada práctica en su `readme_exercise.md`, los
> ejercicios en los scripts `.py` y vuestras respuestas en los bloques `Respuesta:` del
> propio código.

## Contenido

| Práctica | Carpeta | Teoría y tareas | Temas |
|---|---|---|---|
| P1 | [`src/exercise_01`](src/exercise_01) | [readme](src/exercise_01/readme_exercise.md) | Entorno (Git, VS Code, uv), Python, cargar y guardar imágenes |
| P2 | [`src/exercise_02`](src/exercise_02) | [readme](src/exercise_02/readme_exercise.md) | La imagen como matriz: tipos de dato, canales, *slicing*, máscaras |
| P3 | [`src/exercise_03`](src/exercise_03) | [readme](src/exercise_03/readme_exercise.md) | Histograma, ecualización, CLAHE, umbralizado en gris (Otsu, local) y en color (RGB, HSV, Lab) |
| P4 | [`src/exercise_04`](src/exercise_04) | [readme](src/exercise_04/readme_exercise.md) | Convolución, suavizado, realce, gradiente (Sobel, Canny, Frangi), morfología |
| P5 | [`src/exercise_05`](src/exercise_05) | [readme](src/exercise_05/readme_exercise.md) | Conectividad, etiquetado, `regionprops`, descriptores geométricos |
| P6 *(opcional)* | [`src/exercise_06`](src/exercise_06) | [readme](src/exercise_06/readme_exercise.md) | *Machine learning*: K-Means y kNN con descriptores geométricos |
| P7 *(opcional)* | [`src/exercise_07`](src/exercise_07) | [readme](src/exercise_07/readme_exercise.md) | Descriptores de color (Lab) y textura (LBP); segmentación de imágenes aéreas |
| P8 | [`src/exercise_08`](src/exercise_08) | [readme](src/exercise_08/readme_exercise.md) | *Deep learning* con PyTorch: CNN en CIFAR-10 |

Las prácticas **P6 y P7 son de ampliación**: se hacen si el calendario del curso lo
permite. Fechas en [docs/calendario.md](docs/calendario.md) y criterios de entrega en
[docs/evaluacion.md](docs/evaluacion.md).

### Estructura del repositorio

```text
src/
  exercise_01 … exercise_08/   # un script por bloque de ejercicios + readme_exercise.md
  utils/                       # paths.py (rutas), io.py (cargar/guardar), viz.py (figuras), cli.py (--test)
data/                          # imágenes de entrada de las prácticas
outs/exercise_XX/              # vuestras figuras de salida (SE SUBEN a Git: son parte de la entrega)
docs/                          # evaluación, calendario y figuras de la teoría
tests/                         # tests automáticos (pytest)
```

## Instalación

Sigue esta sección si instalas las herramientas en tu propio ordenador. En el laboratorio
de la universidad ya está hecho: salta a [Abrir el repositorio en VS Code](#abrir-el-repositorio-en-vs-code).

### Instalar las aplicaciones

#### macOS
1. Instala [Visual Studio Code](https://code.visualstudio.com/download).
2. Instala Git (vienen con las *Xcode Command Line Tools*):
   ```bash
   xcode-select --install
   ```
3. Instala el gestor de Python `uv`:
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
   Cierra y vuelve a abrir la terminal para que `uv` esté en el `PATH`.

#### Linux
1. Instala [Visual Studio Code](https://code.visualstudio.com/download) y Git
   (`sudo apt install git make` en Debian/Ubuntu).
2. Instala `uv`:
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

#### Windows
1. Instala [Visual Studio Code](https://code.visualstudio.com/download) y
   [Git para Windows](https://git-scm.com/downloads/win).
2. Instala `uv` en PowerShell:
   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```
   Reinicia la terminal o añade `uv` al `PATH` de la sesión actual:
   ```powershell
   $env:Path += ";$env:USERPROFILE\.local\bin"
   ```

No hace falta instalar Python a mano: `uv` descarga la versión indicada en
`.python-version` (3.12).

### Configurar las políticas de Windows

1. Abre PowerShell **como administrador**.
2. Habilita las rutas largas:
   ```powershell
   New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name "LongPathsEnabled" -Value 1 -PropertyType DWORD -Force
   ```
3. Permite ejecutar scripts para tu usuario (necesario para activar el entorno):
   ```powershell
   Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
   ```

## Configurar el entorno de desarrollo

1. Abre VS Code e instala las extensiones **Python**, **Python Debugger** y **Ruff**
   (recomendadas también: *Git Graph* y *Markdown Preview Mermaid Support*). Al abrir el
   repositorio, VS Code te las propondrá (`.vscode/extensions.json`).
2. Configura Git (en una terminal de VS Code: menú *Terminal → New Terminal*):
   ```bash
   git config --global user.name "Tu Nombre"
   git config --global user.email "tu@email.com"
   git config --global pull.rebase false
   git config --global pull.ff false
   ```
   O con el objetivo `git-config`:
   ```bash
   make git-config GIT_NAME="Tu Nombre" GIT_EMAIL="tu@email.com"   # macOS / Linux
   make.bat git-config "Tu Nombre" "tu@email.com"                  # Windows
   ```

## Abrir el repositorio en VS Code

1. Acepta la asignación de **GitHub Classroom** (enlace en eGela) y crea o únete a tu
   equipo (ver [docs/evaluacion.md](docs/evaluacion.md)). GitHub creará vuestro repositorio.
2. En VS Code abre la paleta de comandos (`Ctrl+Shift+P` / `Cmd+Shift+P`), escribe
   **Git: Clone**, elige *Clone from GitHub* y selecciona **vuestro** repositorio.
3. Elige una carpeta de destino con una ruta corta (p. ej. `C:\practicas_sspp`) y ábrela
   (*File → Open Folder…*).

## Crear el entorno

En una terminal de VS Code, en la raíz del repositorio:

```bash
uv sync              # o: make install  /  make.bat install
```

Activa el entorno (opcional si usas siempre `uv run`):

- macOS / Linux:
  ```bash
  source .venv/bin/activate
  ```
- Windows (PowerShell):
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```

En VS Code selecciona el intérprete del entorno: `Ctrl+Shift+P` → **Python: Select
Interpreter** → `.venv`.

> La primera instalación descarga PyTorch (práctica 8) y puede tardar unos minutos.

## Ejecutar y depurar los ejercicios

Cada script se ejecuta **como módulo desde la raíz del repositorio**:

```bash
uv run python -m src.exercise_03.t01_operaciones_histograma --list         # lista los ejercicios
uv run python -m src.exercise_03.t01_operaciones_histograma                # ejecuta los de por defecto
uv run python -m src.exercise_03.t01_operaciones_histograma --test do_test02
uv run python -m src.exercise_03.t01_operaciones_histograma --test all
```

En VS Code:

1. Abre el script del ejercicio.
2. Ve a *Run and Debug* (`Ctrl+Shift+D`) y elige **Python: ejercicio actual** (o
   **Python: ejercicio actual (elegir --test)** para indicar qué ejercicio ejecutar).
3. Pon puntos de ruptura (`F9`) y pulsa `F5`; avanza con `F10` / `F11`.

Las rutas a los datos y a las salidas se resuelven siempre desde `src/utils/paths.py`
(`data_path(...)` y `output_dir(...)`), así que no dependen de la carpeta desde la que
ejecutes.

## Cómo responder y entregar

1. En cada script, debajo de cada `TODO:` hay un bloque `Respuesta:`. Escribe ahí tu
   respuesta (y rellena *Grupo* e *Integrantes* en la cabecera del fichero).
2. Completa el código pedido y comenta lo que hace cada bloque.
3. Guarda las figuras pedidas en `outs/exercise_XX/` (los scripts ya lo hacen).
4. Sube los cambios a GitHub (*commit* + *push*):
   ```bash
   git add src outs
   git commit -m "feat(p3): umbralizado de color"
   git push
   ```
5. Para formalizar la entrega, sube a **eGela** un `.zip` del repositorio. La corrección
   se hace sobre **GitHub**.

## Comprobaciones (opcional)

```bash
make test      # pytest sin ventanas (MPLBACKEND=Agg)   ·  Windows: make.bat test
make lint      # ruff check
make format    # ruff format
```

## Licencia

Ver [LICENSE](LICENSE).
