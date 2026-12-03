# Práctica 7 (opcional / ampliación) · Descriptores de color y textura

> **Práctica de ampliación:** se hace si el calendario lo permite
> ([docs/calendario.md](../../docs/calendario.md)). Requiere la teoría de la
> [práctica 6](../exercise_06/readme_exercise.md) (descriptores, kNN, K-Means).
>
> **Objetivo:** segmentar una imagen aérea (Donostia) en zonas —agua, playa, edificios,
> vegetación…— describiendo cada ventana por su **color** y su **textura** y
> clasificándola de forma no supervisada y supervisada.
>
> **Scripts:** `t01_feature_extraction_classification.py` (P07.01–03),
> `t02_feature_extraction_classification.py` (P07.04) · **Salidas:** `outs/exercise_07/`

## 1. De imagen a «imagen de descriptores»

En la práctica 6 cada **objeto** tenía un vector de descriptores. Ahora queremos
clasificar **zonas** de la imagen, así que calculamos un descriptor por cada ventana de
tamaño `WINDOW_SIZE` desplazada con paso `STEP`. Una imagen $M\times N\times3$ se
convierte en una imagen de descriptores $M'\times N'\times K$:

$$M' \approx \frac{M - W}{s} + 1,\qquad N' \approx \frac{N - W}{s} + 1$$

donde $W$ es el tamaño de ventana y $s$ el paso. Cada «píxel» de esa imagen es el vector
de $K$ características de una ventana; sobre él aplicamos K-Means o kNN igual que antes.

## 2. Descriptor de color

Media y desviación típica de cada canal **CIELab** en la ventana (recuerda: en Lab la
distancia euclídea ≈ diferencia perceptual de color):

$$\mu_c = \frac{1}{W^2}\sum_{(i,j)\in\Omega} f_c(i,j) \qquad
\sigma_c = \sqrt{\frac{1}{W^2}\sum_{(i,j)\in\Omega}\bigl(f_c(i,j)-\mu_c\bigr)^2},
\qquad c\in\{L,a,b\}$$

## 3. Descriptor de textura: *Local Binary Patterns* (LBP)

Para cada píxel se comparan sus $P$ vecinos situados en un círculo de radio $R$ con el
píxel central $g_c$ y se forma un código binario:

$$\text{LBP}_{P,R} = \sum_{p=0}^{P-1} s(g_p - g_c)\,2^p,\qquad
s(x)=\begin{cases}1 & x\ge0\\0 & x<0\end{cases}$$

Con la variante **uniforme** (invariante a rotación, `method="uniform"`), los códigos con
como mucho dos transiciones 0↔1 se agrupan según su número de unos ($P+1$ valores) y el
resto en una única etiqueta: hay $P+2$ códigos posibles. En el script el LBP se calcula sobre
cada canal R, G y B (en `uint8`) y el descriptor de textura de cada
ventana es el **histograma normalizado** de esos $P+2$ códigos (`N_BINS = P + 2` en el
script). LBP describe bordes, esquinas, zonas planas… y es robusto a cambios de
iluminación monótonos.

## 4. Normalización

Los descriptores de color y de textura tienen rangos distintos; antes de calcular
distancias se escalan (`StandardScaler`: $z = (x-\mu)/\sigma$) para que ninguno domine.

## 5. Tareas

```bash
uv run python -m src.exercise_07.t01_feature_extraction_classification --list
uv run python -m src.exercise_07.t01_feature_extraction_classification --test do_test_unsupervised
uv run python -m src.exercise_07.t02_feature_extraction_classification
```

| Ejercicio | Función | Qué hay que hacer |
|---|---|---|
| P07.01 | `do_test_descriptores` | Analizar cada descriptor y el efecto de `WINDOW_SIZE` y `STEP` |
| P07.02 | `do_test_unsupervised` | K-Means: variar nº de clases y descriptores (`use_color`, `use_texture`) |
| P07.03 | `do_test_supervised` | kNN interactivo: marcar con el ratón puntos de cada clase; analizar confusiones |
| P07.04 | `do_test_segmentar_clase` | Segmentar **una** clase definiendo `ROIS_CLASE` y `ROIS_RESTO` |

> `do_test_supervised` necesita una ventana interactiva para hacer clic (`ginput`); en
> modo no interactivo (tests, servidor) se omite. P07.04 hace lo mismo sin ratón, con
> rectángulos definidos en el código, por lo que sus resultados son reproducibles.

Pasos sugeridos para P07.04:

1. Elige `CLASE_OBJETIVO` (bosque, edificios, agua, arena…).
2. Define en `ROIS_CLASE` rectángulos `(fila_ini, fila_fin, col_ini, col_fin)` que
   contengan sólo esa clase y en `ROIS_RESTO` ejemplos del resto de la imagen (puedes leer
   coordenadas pasando el ratón sobre la figura de matplotlib).
3. Empieza con descriptores de color; después añade textura y compara.
4. Entrena, segmenta y guarda `outs/exercise_07/fig_segmentacion_<clase>.png`.
5. Analiza falsos positivos y falsos negativos.

Responde en los bloques `Respuesta:` y sube los cambios.
