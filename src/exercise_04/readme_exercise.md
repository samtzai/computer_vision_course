# Práctica 4 · Filtrado espacial y operaciones morfológicas

> **Objetivo:** filtrar imágenes por convolución para restaurarlas, realzarlas y extraer
> sus bordes, y usar la morfología matemática para limpiar imágenes binarias y estimar el
> fondo.
>
> **Scripts:** `t01_filtrado_espacial.py` (P04.01–06), `t02_filtrado_morfologico.py`
> (P04.07–09) · **Salidas:** `outs/exercise_04/` · Duración: 2 sesiones (P4 y P4b).

## 1. Filtrado espacial

El filtrado espacial es una herramienta básica en visión artificial: restauración,
eliminación de ruido, realce, detección de bordes, extracción de características…

Recordemos que una imagen es una **función** (generalmente bidimensional) definida sobre un
rectángulo finito, el **dominio**, que toma valores en un **rango**:

$$f : [a,b]\times[c,d] \rightarrow [0, 255]$$

En una imagen en gris la respuesta es un escalar, $f(x,y) = v$; en una imagen en color es un
vector de tres canales:

$$f(x,y) = \begin{bmatrix} r(x,y) \\ g(x,y) \\ b(x,y) \end{bmatrix}$$

### 1.1 Ruido

Las imágenes reales tienen ruido; los más habituales son el **gaussiano** (aditivo, en
todos los píxeles) y el **impulsivo o «sal y pimienta»** (píxeles aislados blancos o negros).
La función `add_noise_to_image()` del script añade estos ruidos a una imagen.

![Original, sal y pimienta, impulsivo y gaussiano](../../docs/figures/04_tipos_ruido.webp)

### 1.2 Convolución en imágenes

La convolución filtra una imagen $f$ con un filtro (núcleo) $h$ de tamaño
$(2M+1)\times(2N+1)$, mucho menor que la imagen. Cada píxel de la imagen resultante $F$ es
la suma de los píxeles vecinos multiplicados por los pesos del filtro centrado en ese punto:

$$F(y,x) = \sum_{i=-M}^{M}\sum_{j=-N}^{N} f(y+i,\,x+j)\cdot h(i,j)$$

> Estrictamente esto es una **correlación**; la convolución invierte el núcleo
> ($h(-i,-j)$). Para núcleos simétricos ambas coinciden.

Paso a paso para un filtro de media $3\times3$ ($h = \tfrac19\mathbf{1}_{3\times3}$):

![Convolución paso a paso](../../docs/figures/04_convolucion_paso_a_paso.webp)
![Resultado de la convolución](../../docs/figures/04_convolucion_resultado.webp)

Eligiendo otros pesos la respuesta es distinta: suavizado, realce o detección de bordes.

### 1.3 Filtros de suavizado lineales

- **Media:** todos los vecinos contribuyen igual, sin importar la distancia.
- **Gaussiano:** los vecinos más alejados contribuyen menos:
  $h(i,j) \propto e^{-\frac{i^2+j^2}{2\sigma^2}}$.

![Filtro de media frente a filtro gaussiano](../../docs/figures/04_media_vs_gaussiano.webp)

> Los núcleos de suavizado se normalizan para que sus pesos **sumen 1**, y así conservan
> la intensidad media de la imagen.

### 1.4 Filtros de suavizado no lineales: mediana

Con ruido **sal y pimienta** los filtros lineales no suavizan bien: «reparten» el píxel
erróneo entre sus vecinos. El **filtro de mediana** sustituye cada píxel por la mediana
de su vecindad, eliminando el ruido con menor alteración de la imagen (conserva bordes).

![Filtro de media frente a mediana](../../docs/figures/04_media_vs_mediana.webp)

### 1.5 Filtros de realce (*unsharp masking*)

Combinando filtros gaussianos se extraen los **detalles** (altas frecuencias) y se suman
para re-enfatizar la imagen:

$$I_{\text{realzada}} = I + k\,\bigl(I - G_\sigma * I\bigr)$$

![Realce: original, suavizada, detalle y afilada](../../docs/figures/04_realce.webp)

### 1.6 Filtros de borde: gradiente y Sobel

El gradiente de una imagen es el vector de derivadas parciales:

$$\nabla f(x,y) = \begin{bmatrix} G_x \\ G_y \end{bmatrix}
= \begin{bmatrix} \dfrac{\partial f}{\partial x} \\[4pt] \dfrac{\partial f}{\partial y} \end{bmatrix}
\qquad
G_x \approx \frac{f(x+\Delta x) - f(x-\Delta x)}{2\,\Delta x}, \quad
G_y \approx \frac{f(y+\Delta y) - f(y-\Delta y)}{2\,\Delta y}$$

Es decir, la resta entre el píxel posterior y el anterior. Para reducir el ruido se usa el
**filtro de Sobel**, que pondera la vecindad:

$$G_x = \begin{bmatrix} -1 & 0 & 1 \\ -2 & 0 & 2 \\ -1 & 0 & 1 \end{bmatrix}
\qquad
G_y = \begin{bmatrix} -1 & -2 & -1 \\ 0 & 0 & 0 \\ 1 & 2 & 1 \end{bmatrix}$$

A partir de $G_x$ y $G_y$ se calculan el **módulo** y el **ángulo** del gradiente:

$$|G| = \sqrt{G_x^2 + G_y^2} \qquad \phi(x,y) = \arctan\frac{G_y}{G_x}$$

(en código usa `np.arctan2(gy, gx)`, que resuelve el cuadrante).

![Gradiente horizontal, vertical, módulo y ángulo](../../docs/figures/04_gradiente.webp)

Detectores más elaborados: **Canny** (gradiente + supresión de no máximos + histéresis
con dos umbrales) y **Frangi** (resalta estructuras tubulares como vasos o grietas a
partir de la matriz hessiana a varias escalas).

## 2. Operaciones morfológicas

Son filtros **no lineales** que se aplican sobre todo a imágenes binarias. A partir de una
imagen binaria $A$ y un **elemento estructural** $B$ se definen operaciones de conjuntos.

![Objeto A y elemento estructural B](../../docs/figures/04_morf_objeto.webp)

### 2.1 Dilatación $A \oplus B$

El elemento estructural se desliza sobre la imagen; cuando se superpone con algún píxel
blanco, el píxel central se pone a 1. Símil: una **brocha** que añade capas de pintura y el
objeto engorda.

![Concepto de dilatación](../../docs/figures/04_morf_dilatacion_concepto.webp)

| Original | Dilatación |
|:---:|:---:|
| ![](../../docs/figures/04_morf_original.webp) | ![](../../docs/figures/04_morf_dilatacion_ejemplo.webp) |

### 2.2 Erosión $A \ominus B$

El píxel central se mantiene a 1 sólo si **todos** los elementos del elemento estructural
coinciden con unos del objeto; si no, se pone a 0. Símil: una **lija** que quita capas y el
objeto adelgaza.

![Concepto de erosión](../../docs/figures/04_morf_erosion_concepto.webp)

| Original | Erosión |
|:---:|:---:|
| ![](../../docs/figures/04_morf_original.webp) | ![](../../docs/figures/04_morf_erosion_ejemplo.webp) |

### 2.3 Apertura y cierre

- **Apertura** $A \circ B = (A \ominus B) \oplus B$: erosión seguida de dilatación.
  Mantiene el tamaño del objeto pero **separa** regiones unidas por istmos finos y elimina
  objetos pequeños.
- **Cierre** $A \bullet B = (A \oplus B) \ominus B$: dilatación seguida de erosión.
  Mantiene el tamaño pero **une** objetos cercanos y **cierra** pequeños agujeros.

![Concepto de apertura y cierre](../../docs/figures/04_morf_apertura_cierre_concepto.webp)

| Original | Apertura | Cierre |
|:---:|:---:|:---:|
| ![](../../docs/figures/04_morf_original.webp) | ![](../../docs/figures/04_morf_apertura_ejemplo.webp) | ![](../../docs/figures/04_morf_cierre_ejemplo.webp) |

### 2.4 Morfología en niveles de gris

- **Dilatación** = filtro de **máximos** (cada píxel toma el máximo de su vecindad).
- **Erosión** = filtro de **mínimos**.
- **Apertura**: elimina los **picos claros** más pequeños que el elemento estructural.
- **Cierre**: elimina los **valles oscuros** más pequeños que el elemento estructural.

![Apertura y cierre en niveles de gris](../../docs/figures/04_morf_gris_concepto.webp)

Resultados en binario (arriba) y en gris (abajo):

![Erosión y dilatación en binario y en gris](../../docs/figures/04_morf_erosion_dilatacion_ejemplo.webp)
![Apertura y cierre en binario y en gris](../../docs/figures/04_morf_apertura_cierre_ejemplo.webp)

> **Truco de la práctica:** un **cierre en gris** con un elemento estructural mayor que los
> dígitos del sudoku los elimina y deja sólo el **fondo** (la iluminación). Dividiendo o
> restando la imagen por ese fondo se corrige la iluminación no homogénea antes de
> umbralizar. Lo reutilizarás con los granos de arroz en la práctica 5.

En `skimage.morphology`: `erosion`, `dilation`, `opening`, `closing` (sirven para imágenes
binarias y en gris) y elementos estructurales `footprint_rectangle((alto, ancho))`,
`disk(r)`, `diamond(r)`…

## 3. Tareas

```bash
uv run python -m src.exercise_04.t01_filtrado_espacial --list
uv run python -m src.exercise_04.t01_filtrado_espacial --test do_test_gradiente_imagen
uv run python -m src.exercise_04.t02_filtrado_morfologico --test all
```

**`t01_filtrado_espacial.py`** — restaurar una imagen con ruido, realzarla y extraer bordes.

| Ejercicio | Función | Qué hay que hacer |
|---|---|---|
| P04.01 | `do_test_efectos_filtros_lineales` | Efecto de los filtros A, B y C; normalización |
| P04.02 | `do_test_restauracion_imagen` | Restaurar la mariposa con ruido (gaussiano vs mediana) |
| P04.03 | `do_test_afilado_imagen` | Afilar una imagen borrosa |
| P04.04 | `do_test_gradiente_imagen` | Sobel: $G_x$, $G_y$, módulo y ángulo |
| P04.05 | `do_test_canny` | Canny y sus parámetros |
| P04.06 | `do_test_frangi` | Frangi y sus parámetros |

**`t02_filtrado_morfologico.py`** — técnicas morfológicas para el filtrado.

| Ejercicio | Función | Qué hay que hacer |
|---|---|---|
| P04.07 | `do_test_binary_morphology_filter_1` | Erosión, dilatación, apertura y cierre con tres elementos estructurales |
| P04.08 | `do_test_gray_morphology` | Estimar el fondo con un cierre y corregir la iluminación |
| P04.09 | `do_test_binary_morphology_filter_2` | Cadena de filtros para quedarse con dígitos y retícula |

Guarda las figuras en `outs/exercise_04/`, responde en los bloques `Respuesta:` y sube los
cambios.
