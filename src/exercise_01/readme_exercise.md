# Práctica 1 · Instalación del entorno e introducción a Python

> **Objetivo:** dejar listo el entorno de trabajo (Git + VS Code + uv + Python), entender
> la estructura del repositorio y hacer el primer *commit* con una figura propia.
>
> **Scripts:** `t00_welcome2python.py`, `t01_load_image.py`, `t01_plantilla_estudiante.py`
> · **Salidas:** `outs/exercise_01/`

## 1. Introducción: ¿qué es la visión por computador?

La visión por computador es la disciplina que permite **adquirir, procesar, analizar e
interpretar** señales con una estructura ordenada espacialmente: imágenes en blanco y negro
o color de móviles y cámaras, imágenes médicas (resonancia, rayos X), imágenes
multiespectrales o de radiofrecuencia de satélites y telescopios, etc.

Estas técnicas permitieron, ya a principios de los años noventa, automatizar infinidad de
controles de calidad industriales en entornos controlados:

| Volumen de madera | Llenado de baterías | Fileteado de tornillos |
|:---:|:---:|:---:|
| ![](../../docs/figures/01_app_1990_madera.webp) | ![](../../docs/figures/01_app_1990_baterias.webp) | ![](../../docs/figures/01_app_1990_tornillos.webp) |

*Aplicaciones de visión artificial de principios de los noventa. Fuente: Tecnalia Research & Innovation.*

Con el avance de la computación, las aplicaciones han crecido en cantidad y complejidad.
Hoy hay sistemas que razonan con precisión superior a la de un experto humano (por ejemplo
en imagen radiológica) o que permiten la conducción autónoma:

| Enfermedades en plantas | Biopsia óptica (MPT) | Composición del acero (hiperespectral) |
|:---:|:---:|:---:|
| ![](../../docs/figures/01_app_2018_plantas.webp) | ![](../../docs/figures/01_app_2018_biopsia_optica.webp) | ![](../../docs/figures/01_app_2018_acero.webp) |

*Aplicaciones desarrolladas en 2018. Fuente: Tecnalia Research & Innovation.*

Hoy la visión artificial va de la mano de la inteligencia artificial. Existen librerías que
nos abstraen de la base matemática, pero **conocer la base es imprescindible** para crear
nuevos modelos y aplicaciones.

### Objetivos docentes

1. **Técnicas básicas de visión artificial**: *operar* (abrir, guardar, copiar),
   *enfatizar* (restaurar, eliminar ruido, mejorar la visualización), *describir*
   (representar una imagen por su color, forma y textura) y *clasificar* (asociar esas
   características a una clase con un clasificador sencillo).
2. **Python**, el lenguaje líder en programación científica, IA y visión artificial.
3. **Control de versiones con Git**: hoy todo el software se desarrolla con sistemas de
   control de versiones; aquí lo usaremos también para entregar las prácticas.

### ¿Por qué Python y no una librería industrial?

Existen librerías industriales (Halcon de MVTec, LabVIEW…) que permiten crear aplicaciones
complejas rápidamente, pero ocultan la lógica interna: acaba uno combinando funciones sin
entender qué hay debajo. En estas prácticas queremos que **desarrolléis vuestros propios
algoritmos** de forma transparente, apoyándonos en `numpy` (cálculo numérico), `scipy`
(cálculo científico) y `scikit-image` (análisis de imagen).

| Librería | Lenguaje | Prog. científica | Prototipado rápido | Coste | Potencia | Despliegue industrial | Despliegue web |
|---|---|:-:|:-:|:-:|:-:|:-:|:-:|
| scikit-image | Python | 10 | 9 | 10 | 8 | 4 | 9 |
| scikit-learn | Python | 10 | 9 | 10 | 8 | 4 | 9 |
| PyTorch | Python | 10 | 9 | 10 | 8 | 4 | 9 |
| MATLAB | MATLAB | 8 | 9 | 3 | 8 | 6 | 5 |
| Halcon | C++ | 6 | 7 | 6 | 8 | 10 | 4 |
| LabVIEW | LabVIEW | 6 | 8 | 8 | 6 | 10 | 5 |
| OpenCV | C++/Python | 8 | 7 | 10 | 8 | 7 | 5 |

*Valoración orientativa (0–10) de los profesores.*

### Librerías que usaremos

| Librería | Uso |
|---|---|
| [numpy](https://numpy.org/) | Manejo de matrices (las imágenes son matrices) |
| [scipy](https://scipy.org/) | Cálculo científico (convoluciones, `ndimage`…) |
| [scikit-image](https://scikit-image.org/) | Procesamiento de imagen |
| [scikit-learn](https://scikit-learn.org/) | Aprendizaje automático (*machine learning*) |
| [PyTorch](https://pytorch.org/) | *Deep learning* (práctica 8) |
| [matplotlib](https://matplotlib.org/) | Visualización |
| [OpenCV](https://opencv.org/) | No la usaremos en las prácticas, pero es una librería de visión muy potente (ya instalada como `opencv-python-headless`) |

Estas librerías cambian rápido, así que no tiene sentido un tutorial exhaustivo:
consultad su documentación en línea. Al final de este documento hay un resumen de los
submódulos de `scikit-image`.

## 2. Instalación del entorno

Necesitas **Git**, **VS Code** (con las extensiones *Python* y *Ruff*) y **uv** (gestor de
Python y dependencias; instala él mismo la versión de Python correcta). Las instrucciones
paso a paso para macOS, Linux y Windows están en el [README del repositorio](../../README.md#instalación).

### Acceso al proyecto de prácticas (GitHub Classroom)

1. Entra en el enlace de la asignación de GitHub Classroom que encontrarás en eGela.
2. Vincula tu cuenta de GitHub con tu nombre en la lista de estudiantes.
3. Crea o únete a un **equipo (máximo 3 personas)**, que debe coincidir con el equipo de
   prácticas de la asignatura. Nómbralo `SSPP_<curso>_GRUPO_XX` (por ejemplo
   `SSPP_2526_GRUPO_07`), donde `XX` es vuestro número de grupo en eGela.
4. GitHub creará vuestro repositorio a partir de esta plantilla.

### Clonar el repositorio desde VS Code

1. En VS Code: `Ctrl/Cmd+Shift+P` → **Git: Clone** (o *Clone Git Repository…* en la
   pantalla de bienvenida).
2. Pega la URL de **vuestro** repositorio (botón verde *Code* en github.com).
3. Elige la carpeta de destino y abre el proyecto.
4. Ejecuta `make install` (o `make.bat install` en Windows, o `uv sync`) y selecciona el
   intérprete `.venv` (`Ctrl/Cmd+Shift+P` → *Python: Select Interpreter*).

## 3. Tareas de la práctica 1

1. **P01.01** — Ejecuta `t00_welcome2python.py`, entiende cada bloque y **depúralo paso a
   paso** en VS Code (pon un punto de ruptura con `F9` y avanza con `F10`/`F11`; la
   configuración *Python: ejercicio actual* de `.vscode/launch.json` ejecuta el fichero
   abierto).
   ```bash
   uv run python -m src.exercise_01.t00_welcome2python
   ```
2. **P01.02** — Ejecuta `t01_load_image.py`. Abre `src/utils/io.py` y `src/utils/viz.py`
   y localiza las funciones de carga, guardado y visualización que usaremos en todo el
   curso.
3. **P01.03** — Modifica `t01_plantilla_estudiante.py` para que:
   - cargue cualquier otra imagen de `data/` y la visualice;
   - escriba por pantalla el valor del píxel **fila = 30, columna = 50**;
   - pinte la imagen con vuestro nombre y el valor del píxel en el título;
   - guarde la figura en `outs/exercise_01/figura_prueba.png`.
4. Responde en cada bloque `Respuesta:` del código y **sube los cambios** (ver abajo).

## 4. Actualizar el repositorio de código

- **Subir cambios** (*commit* + *push*): en la vista *Source Control* de VS Code selecciona
  los ficheros modificados (`src/` y `outs/`), escribe un mensaje y pulsa **Commit & Push**
  (o *Sync Changes*). Visita la web de vuestro repositorio y comprueba que han cambiado.
- **Descargar cambios** (*pull*): si trabajáis desde varios ordenadores o un compañero ha
  subido código, actualizad antes con **Pull**. Git gestiona todas las versiones y permite
  trabajar a varias personas sobre el mismo código.

Desde la terminal es equivalente a:

```bash
git pull
git add src outs
git commit -m "feat(p1): plantilla con figura de prueba"
git push
```

> **Nota:** no es habitual ni recomendable subir ficheros binarios a Git (para eso existen
> herramientas como [DVC](https://dvc.org/)). Aquí haremos una excepción y subiremos las
> imágenes y figuras de `outs/`.

## 5. Evaluación y entrega

No hay informe de prácticas: **la evaluación se hace sobre el propio repositorio**
(detalles en [docs/evaluacion.md](../../docs/evaluacion.md)).

- **Código fuente**: completad las plantillas y comentad lo que hace cada bloque.
- **Respuestas**: cada `TODO:` del código tiene debajo un bloque `Respuesta:` donde
  escribís vuestra respuesta.
- **Salidas**: las figuras pedidas se guardan en `outs/exercise_XX/` y se suben a Git.
- Para formalizar la entrega se sube a **eGela** un `.zip` con el código; la corrección
  se hace desde **GitHub**.

## Anexo: submódulos de scikit-image

| Submódulo | Uso |
|---|---|
| `skimage.color` | Conversión entre espacios de color |
| `skimage.data` | Imágenes de ejemplo |
| `skimage.draw` | Dibujo de formas |
| `skimage.exposure` | Intensidad, histograma, ecualización |
| `skimage.feature` | Detección y extracción de características |
| `skimage.filters` | Realce, detección de bordes, umbralizado |
| `skimage.graph` | Operaciones con grafos |
| `skimage.io` | Entrada/salida |
| `skimage.measure` | Análisis de conectividad, `regionprops` |
| `skimage.morphology` | Dilatación, erosión… |
| `skimage.restoration` | Deconvolución, eliminación de ruido |
| `skimage.segmentation` | Segmentación |
| `skimage.transform` | Transformaciones geométricas |

### Otras librerías de Python útiles

| Librería | Uso |
|---|---|
| NumPy | Operaciones matriciales; base del resto |
| SciPy | Capacidades numéricas y científicas sobre NumPy |
| pandas | Gestión de *datasets* tabulares |
| joblib | Paralelización |
| Pillow (PIL) | Lectura/escritura de imágenes |
| matplotlib | Visualización |
| OpenCV | Algoritmos de visión de alto nivel |
| PyTorch | *Deep learning* |
| Open3D / PCL | Nubes de puntos 3D (visión en robótica) |
