# Práctica 5 · Análisis de imágenes binarias

> **Objetivo:** separar los objetos de una imagen binaria (etiquetado por conectividad),
> medir sus propiedades geométricas y construir descriptores que usaremos para clasificar.
>
> **Scripts:** `t01_connectivity.py` (P05.01–04), `t02_feature_extraction.py`
> (P05.05–06) · **Salidas:** `outs/exercise_05/`

## 1. Conectividad y etiquetado

Tras una segmentación adecuada, una imagen binaria contiene objetos de interés (píxeles
blancos) sobre un fondo (píxeles negros). Pero la imagen binaria **no** permite analizar
cada objeto por separado para extraer sus características **geométricas** (tamaño,
perímetro, número de agujeros, excentricidad…) o de **apariencia** en la imagen original
(color, textura…).

El **etiquetado** asigna a los píxeles de cada objeto un número entero: la imagen pasa a
contener, en cada píxel, el número del objeto al que pertenece (0 = fondo). En
`skimage` se hace con `skimage.measure.label`.

![Imagen binaria e imagen etiquetada](../../docs/figures/05_objetos_etiquetados.webp)

El algoritmo asocia el mismo número a los píxeles **conectados**. Hay dos criterios:

- **Conectividad 4** (`connectivity=1`): sólo vecinos horizontales y verticales.
- **Conectividad 8** (`connectivity=2`): también las diagonales.

$$N_4(i,j) = \{(i\pm1,j),\,(i,j\pm1)\} \qquad N_8(i,j) = N_4(i,j)\cup\{(i\pm1,j\pm1)\}$$

![Conectividad 4 y 8](../../docs/figures/05_conectividad_4_8.webp)

En el ejemplo, con conectividad 8 se obtiene **un único objeto**, y con conectividad 4,
**tres**:

![Resultado del etiquetado](../../docs/figures/05_etiquetado_resultado.webp)

## 2. Filtrado y análisis de *blobs*

Una vez etiquetados, cada objeto (*blob*) se analiza por separado:

![Etiquetado de monedas](../../docs/figures/05_monedas_etiquetadas.webp)

`skimage.measure.regionprops(label_image)` devuelve, para cada objeto:

| Propiedad (`skimage` ≥ 0.26) | Descripción |
|---|---|
| `area` | Número de píxeles del objeto |
| `bbox` | Caja contenedora (*bounding box*) `(min_fila, min_col, max_fila, max_col)` |
| `area_bbox` | Área de la caja contenedora |
| `centroid` | Centro del objeto |
| `area_convex` | Área del objeto convexo equivalente |
| `image_convex` | Imagen de la envolvente convexa |
| `eccentricity` | Excentricidad de la elipse equivalente (0 = círculo, →1 = alargada) |
| `equivalent_diameter_area` | Diámetro de un círculo de igual área |
| `euler_number` | Nº de objetos − nº de agujeros |
| `extent` | Fracción de la caja contenedora que ocupa el objeto: `area / area_bbox` |
| `label` | Etiqueta del objeto; su máscara es `label_image == label` |
| `axis_major_length` | Longitud del eje mayor de la elipse equivalente |
| `axis_minor_length` | Longitud del eje menor de la elipse equivalente |
| `orientation` | Ángulo de la elipse equivalente |
| `perimeter` | Perímetro |
| `solidity` | `area / area_convex` |

> Los nombres antiguos (`major_axis_length`, `bbox_area`, `convex_area`…) están
> obsoletos en `scikit-image` reciente; usa los de la tabla.

Esta información permite recorrer los objetos extrayendo información geométrica: filtrar
los demasiado pequeños (ruido), los que tocan el borde (`skimage.segmentation.clear_border`),
contar, medir…

Un **descriptor** es un vector de números que describe un objeto. Por ejemplo, con
`extraer_descriptores()` (`t02_feature_extraction.py`) cada figura geométrica queda
descrita por `[area, extent, solidity, eccentricity]`; lo reutilizaremos en la práctica 6
para clasificar.

## 3. Tareas

```bash
uv run python -m src.exercise_05.t01_connectivity --list
uv run python -m src.exercise_05.t01_connectivity --test do_test_image_granos_arroz
uv run python -m src.exercise_05.t02_feature_extraction --test all
```

**`t01_connectivity.py`** — segmentar imágenes con objetos y medir sus características
geométricas.

| Ejercicio | Función | Qué hay que hacer |
|---|---|---|
| P05.01 | `do_test_image_connectivity_coins` | `label`, `regionprops`, `clear_border`, filtrado por área |
| P05.02 | `do_test_image_connectivity_ellipse` | `centroid`, `orientation`, ejes y `bbox` |
| P05.03 | `do_test_image_granos_arroz` | Control de calidad de una envasadora de arroz: área y longitud (media y desviación) |
| P05.04 | `do_test_image_garbanzos` | Garbanzos y fideos: medir sólo los garbanzos |

Pasos sugeridos para P05.03:

1. Corrige la iluminación no homogénea (apertura en gris para estimar el fondo, o umbral
   local; práctica 3 y 4).
2. Umbraliza y limpia la máscara con morfología binaria.
3. Etiqueta, elimina objetos pequeños y los que tocan el borde.
4. Con `regionprops` mide `area` y `axis_major_length`; pinta la `bbox` de cada grano.
5. Calcula media y desviación típica: $\bar x = \tfrac1n\sum x_k$,
   $s = \sqrt{\tfrac{1}{n-1}\sum (x_k-\bar x)^2}$.

**`t02_feature_extraction.py`** — descriptores discriminativos de figuras geométricas.

| Ejercicio | Función | Qué hay que hacer |
|---|---|---|
| P05.05 | `do_test_image_figuras` | Analizar qué mide cada descriptor y cuáles separan estrellas |
| P05.06 | `do_test_image_figuras_2` | Recuadro rojo a las estrellas y verde a círculos y cuadrados |

Guarda las figuras en `outs/exercise_05/`, responde en los bloques `Respuesta:` y sube los
cambios.
