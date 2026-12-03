# Práctica 2 · Operaciones básicas con imágenes

> **Objetivo:** entender que una imagen es una matriz de NumPy y operar con ella: tipos de
> dato, canales, *slicing*, aritmética y máscaras.
>
> **Scripts:** `t01_operaciones_basicas.py` (P02.01–P02.09), `t02_plantilla.py`
> (P02.10–P02.13, trabajo de Barrio Sésamo) · **Salidas:** `outs/exercise_02/`

## 1. La imagen como función y como matriz

Una imagen en niveles de gris se define como una función bidimensional $f(i, j)$, donde
$i$ y $j$ son las coordenadas espaciales (**fila, columna**) y el valor de $f$ en cada
coordenada es el **nivel de gris** en ese punto. El origen $(0, 0)$ está en la esquina
superior izquierda.

![Coordenadas de una imagen](../../docs/figures/02_coordenadas_imagen.webp)

- El **tamaño** de la matriz depende de la resolución espacial ($M \times N$ píxeles).
- El **tipo de dato** de cada elemento depende de la resolución en intensidad.
- Una imagen en gris tiene **un plano**; una imagen en color, **tres** (RGB, HSV…); una
  imagen multiespectral, **varios**.

![Gris (1 canal) frente a color (3 canales)](../../docs/figures/02_gris_vs_color.webp)

Con `numpy.ndarray` trabajamos sobre ellas de forma muy sencilla: una imagen en gris tiene
`shape == (M, N)` y una en color `shape == (M, N, 3)`.

## 2. Tipo de dato de la imagen

| `dtype` | Rango habitual | Comentario |
|---|---|---|
| `uint8` | 0 … 255 | 0 = negro, 255 = blanco |
| `float` | 0.0 … 1.0 | números reales normalizados |
| `bool` | `False` / `True` | imágenes binarias (máscaras) |

El tipo de dato importa: al operar, algunos tipos **saturan o desbordan** (por ejemplo, al
sumar dos imágenes `uint8`) y se pierde información. Se cambia de tipo con `astype`:

```python
mi_matriz_uint8 = mi_matriz.astype("uint8")
mi_matriz_float = mi_matriz.astype("float")
# de uint8 (0-255) a float (0-1):
imagen_float = imagen_uint8.astype("float") / 255.0
```

`skimage.util.img_as_float` / `img_as_ubyte` hacen esta conversión de forma segura.

## 3. Operaciones básicas

- **Aritméticas:** suma, resta, multiplicación, división, potencia, transpuesta, producto
  matricial…
- **Lógicas:** `&` (and), `|` (or), `^` (xor), `~` (not).
- **Relacionales:** `>`, `<`, `==`, `!=` (devuelven imágenes `bool`).

## 4. El operador `:` (*slicing*)

El operador `:` permite obtener sub-arrays. Usado solo en una dimensión significa «todos
los elementos». Para una imagen RGB `img` de $100 \times 100 \times 3$:

| Operación | Código |
|---|---|
| Píxel RGB en $(i, j)$ | `pixel = img[i, j, :]` |
| Canal rojo de la columna $j$ | `columna = img[:, j, 0]` |
| Canal rojo completo | `canal_r = img[:, :, 0]` |
| Subimagen (ROI) | `roi = img[i1:i2, j1:j2, :]` |

![Accediendo a un subconjunto del array](../../docs/figures/02_slicing.webp)

> Recuerda: el extremo final **no** se incluye (`i1:i2` va de `i1` a `i2-1`) y el
> *slicing* también sirve para **asignar**: `img[:, :, 1] = 0` anula el canal verde.

## 5. Tareas

### 5.1 `t01_operaciones_basicas.py`

```bash
uv run python -m src.exercise_02.t01_operaciones_basicas --list        # lista de ejercicios
uv run python -m src.exercise_02.t01_operaciones_basicas --test do_test04
uv run python -m src.exercise_02.t01_operaciones_basicas --test all
```

Antes de empezar, elige una imagen en color y pon su ruta en `FICHERO_ELEGIDO_ESTUDIANTE`.

| Ejercicio | Función | Qué hay que hacer |
|---|---|---|
| P02.01 | `do_test01` | Comentar el código; `shape`, `size` y `dtype` |
| P02.02 | `do_test02` | Comentar el código (lectura de varias imágenes) |
| P02.03 | `do_test03` | Tamaño y tipo de la imagen; tamaño en el título; guardar figuras |
| P02.04 | `do_test04` | Poner a cero un canal con *slicing* |
| P02.05 | `do_test05` | Recortar una ROI (`[15:350, 180:480, :]`) |
| P02.06 | `do_test06` | Sustituir una ROI por su versión en gris |
| P02.07 | `do_test07` | Cambiar la estatua por el buzo (`fig_test07_recon.png`) |
| P02.08 | `do_test08` | Suma de imágenes, saturación y tipo de dato |
| P02.09 | `do_test09` | Máscaras y umbral (`fig_test09_mascara.png`) |

### 5.2 `t02_plantilla.py`: trabajo de Barrio Sésamo

```bash
uv run python -m src.exercise_02.t02_plantilla
```

1. **P02.10** — Abre `data/color/barrio_sesamo.jpg`, extrae los tres canales R, G y B y
   píntalos por separado. Analiza la relación entre la imagen de gris de cada canal y su
   equivalente en color.
2. **P02.11** — Pon a cero todos los canales menos uno y pinta el resultado (tres
   combinaciones).
3. **P02.12** — Mediante *slicing* extrae las caras de **Coco, Epi, Blas y Triki** y
   visualiza cada una en un *subplot*.
4. **P02.13** — Espinete (`data/color/espinete.jpg`) no está en la foto de grupo:
   inclúyelo mediante *slicing*.
   - **Bonus:** al pegarlo aparece con un recuadro blanco que tapa a otros personajes.
     Cópialo sin el blanco:
     - a) con bucles `for` y condicionales píxel a píxel (más lento), copiando solo los
       colores que no sean blancos, o
     - b) combinando operaciones aritméticas y lógicas: calcula la máscara binaria de los
       píxeles de Espinete que no son blancos, multiplícala por su imagen y súmala a la
       imagen de grupo (con *slicing*) tras anular esa zona.

Escribe tus respuestas en los bloques `Respuesta:` y sube `src/` y `outs/exercise_02/`.
