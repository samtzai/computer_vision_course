# Práctica 3 · Operaciones a nivel de píxel y umbralizado de color

> **Objetivo:** conocer la distribución de intensidades de una imagen (histograma) para
> mejorarla, y convertir imágenes de gris o color en imágenes binarias (umbralizado).
>
> **Scripts:** `t01_operaciones_histograma.py` (P03.01–04),
> `t02_umbralizado_niveles_gris.py` (P03.05–08), `t03_umbralizado_niveles_color.py`
> (P03.09–13) · **Salidas:** `outs/exercise_03/`

## 1. Operaciones de histograma

### 1.1 Concepto de histograma

El histograma $H(v)$ indica, para cada posible valor de intensidad $v$, **cuántos píxeles**
de la imagen tienen esa intensidad. Si se divide por el número total de píxeles se obtiene
la función de densidad de probabilidad:

$$p(v) = \frac{H(v)}{M \cdot N}$$

que da la probabilidad de que un píxel tenga intensidad $v$. Una imagen **subexpuesta**
acumula píxeles a la izquierda (oscuros) y una **sobreexpuesta** a la derecha (claros):

![Subexpuesta, correcta y sobreexpuesta](../../docs/figures/03_exposicion_histograma.webp)

### 1.2 Estirado de histograma (*stretching*)

Transformación **lineal** que lleva el mínimo y el máximo de la imagen (o percentiles
cercanos, para ser robustos a valores atípicos) a los extremos del rango del tipo de dato:

$$g(i,j) = \frac{f(i,j) - f_{\min}}{f_{\max} - f_{\min}}\,(g_{\max} - g_{\min}) + g_{\min}$$

Se consigue una mayor gama de intensidades y mejor visualización
(función `estirar_histograma` del script).

![Estirado de histograma](../../docs/figures/03_estirado_histograma.webp)

### 1.3 Ecualización de histograma

Modifica el histograma para que la probabilidad de cada nivel sea (aproximadamente)
**constante**: la distribución de intensidades se hace homogénea y es más fácil
discriminar información visual. La transformación es la función de distribución acumulada:

$$g(v) = (L-1)\sum_{k=0}^{v} p(k)$$

![Ecualización de histograma](../../docs/figures/03_ecualizado_histograma.webp)

### 1.4 Ecualización adaptativa (CLAHE)

Si la imagen tiene distribuciones de intensidad distintas por regiones, la ecualización
global falla. **CLAHE** (*Contrast Limited Adaptive Histogram Equalization*) ecualiza por
regiones (limitando el contraste) e interpola el resultado
(`skimage.exposure.equalize_adapthist`).

![CLAHE](../../docs/figures/03_clahe.webp)

## 2. Segmentación básica: umbralización

Una tarea de **segmentación** asocia cada píxel con la clase a la que pertenece. Los
algoritmos de *deep learning* realizan segmentaciones semánticas complejas:

![Segmentación semántica de una escena de tráfico](../../docs/figures/03_segmentacion_semantica.webp)

Pero muchas aplicaciones se resuelven con precisión umbralizando la intensidad o el color:

| Original | Umbralizado |
|:---:|:---:|
| ![](../../docs/figures/03_umbral_basico_original.webp) | ![](../../docs/figures/03_umbral_basico_mascara.webp) |

### 2.1 Umbral manual

Se ponen a blanco los píxeles que superan (o no) un umbral $T$ y a cero el resto:

$$b(i,j) = \begin{cases}1 & f(i,j) > T\\ 0 & \text{en otro caso}\end{cases}$$

```python
imagen_binaria = imagen_gris > threshold
```

### 2.2 Umbral con ayuda del histograma: Otsu

Pequeños cambios de iluminación hacen que un umbral fijo no sirva para otras imágenes.
Hay métodos que eligen el umbral óptimo analizando el histograma de cada imagen. El más
conocido es el **método de Otsu**: busca el umbral que **minimiza la varianza intra-clase**
de los dos grupos de píxeles que se forman (equivalentemente, maximiza la varianza
entre clases), es decir, que el histograma de cada grupo sea lo más homogéneo posible:

$$T^* = \arg\min_T \; \omega_0(T)\,\sigma_0^2(T) + \omega_1(T)\,\sigma_1^2(T)$$

| Radiografía | Umbral de Otsu |
|:---:|:---:|
| ![](../../docs/figures/03_otsu_radiografia.webp) | ![](../../docs/figures/03_otsu_radiografia_mascara.webp) |

### 2.3 Umbral local (adaptativo)

Si el fondo no es homogéneo no existe un único umbral válido. En los granos de arroz,
iluminados de forma no homogénea, un umbral global no segmenta bien todos los granos:

| Original | Umbral global |
|:---:|:---:|
| ![](../../docs/figures/03_arroz_original.webp) | ![](../../docs/figures/03_arroz_umbral_global.webp) |

Hay dos soluciones: **restar una estimación del fondo** (morfología, práctica 4) o calcular
un **umbral local** para cada píxel en función de su vecindad
(`skimage.filters.threshold_local`, parámetros `block_size` y `offset`).

## 3. Umbralización en color y modelos de color

Los métodos anteriores valen para imágenes multicanal. El modelo más común es el **cubo
RGB** (rojo, verde, azul), usado por los sistemas electrónicos para capturar y representar
el color:

![Imagen RGB, canales por separado y cubo de color](../../docs/figures/03_rgb_canales_cubo.webp)

RGB **no representa bien la percepción** del color: pequeñas variaciones de color o de
iluminación producen valores RGB muy diferentes. Por eso existen modelos basados en la
percepción humana.

### 3.1 HSV

Se representa como un cono o cilindro. Cada color se define por:

- **Tono (H)**: el color propiamente dicho. Es un **ángulo** (0°–360°; en `skimage`,
  0–1), así que el rojo está en los dos extremos.
- **Saturación (S)**: cantidad de color; poca saturación = gris.
- **Valor/luminancia (V)**: percepción del brillo; valores altos = colores más claros.
  Se puede aproximar como la media (ponderada) de R, G y B.

| Tono | Cono HSV |
|:---:|:---:|
| ![](../../docs/figures/03_tono_hsv.webp) | ![](../../docs/figures/03_cono_hsv.webp) |

HSV permite umbralizados mucho más precisos que RGB porque el tono y la saturación dependen
del color del objeto y de la luz, no de la intensidad reflejada en cada momento.

### 3.2 CIELab

Definido por la CIE para tener un modelo basado en cómo percibe el color el sistema visual
humano y en el que la diferencia perceptual entre colores se mida fácilmente:

- **L**: luminancia (oposición negro–blanco).
- **a**: oposición **verde–rojo**.
- **b**: oposición **azul–amarillo**.

Igual que las células ganglionares humanas, ningún objeto puede ser verde y rojo a la vez,
ni azul y amarillo a la vez. Además, la diferencia percibida entre dos colores corresponde
a la **distancia euclídea** en Lab, muy útil en control de calidad estético:

$$\Delta E = \sqrt{(L_1-L_2)^2 + (a_1-a_2)^2 + (b_1-b_2)^2}$$

| Componentes L, a, b | Proyección sobre a–b |
|:---:|:---:|
| ![](../../docs/figures/03_cielab_ejes.webp) | ![](../../docs/figures/03_cielab_ab.webp) |

## 4. Tareas

```bash
uv run python -m src.exercise_03.t01_operaciones_histograma --list
uv run python -m src.exercise_03.t02_umbralizado_niveles_gris --test all
uv run python -m src.exercise_03.t03_umbralizado_niveles_color --test do_test12
```

**`t01_operaciones_histograma.py`** — histograma, estirado, ecualizado y CLAHE.

| Ejercicio | Qué hay que hacer |
|---|---|
| P03.01 | Comentar la distribución del histograma |
| P03.02 | Analizar estirado y ecualizado paso a paso |
| P03.03 | Repetir con `sudoku.jpg` y analizar CLAHE (`fig_test03_XXX.png`) |
| P03.04 | Repetir con una imagen médica propia (`fig_test04_XXX.png`) |

**`t02_umbralizado_niveles_gris.py`** — umbral manual, Otsu y local.

| Ejercicio | Qué hay que hacer |
|---|---|
| P03.05 | Umbral manual: efecto de `th_value` |
| P03.06 | Otsu: cómo elige el umbral |
| P03.07 | Umbral local: `block_size`, `offset` y la imagen `local_thresh` |
| P03.08 | Segmentar los dígitos del sudoku con el mejor método; pros y contras |

**`t03_umbralizado_niveles_color.py`** — RGB, HSV y CIELab.

| Ejercicio | Qué hay que hacer |
|---|---|
| P03.09 | Canales RGB: ¿por qué aparecen en gris? |
| P03.10 | Canal H en la manzana roja (pista: el tono es un ángulo) |
| P03.11 | Canales L, a, b |
| P03.12 | Combinar umbrales con operaciones lógicas para segmentar la manzana roja |
| P03.13 | Segmentar una fruta del bodegón en al menos dos modelos de color |

Guarda las figuras pedidas en `outs/exercise_03/`, responde en los bloques `Respuesta:` y
sube los cambios.
