# Evaluación y entrega

## Peso en la asignatura

Las prácticas de visión artificial en Python suponen el **40 %** de la nota de la
asignatura. Junto con las de sensórica avanzada (**10 %**) suman el **50 %**.

## No hay informe: se evalúa el repositorio

Para simplificar vuestro trabajo **no se pide informe ni cuaderno**. Toda la evaluación se
hace sobre el código de vuestro repositorio de GitHub:

| Qué se entrega | Dónde |
|---|---|
| Código completado y comentado (cada bloque relevante explicado) | `src/exercise_XX/*.py` |
| Respuestas a las preguntas | Bloques `Respuesta:` bajo cada `TODO:` en el propio código |
| Grupo e integrantes | Cabecera (`Grupo:` / `Integrantes:`) de cada script |
| Figuras e imágenes de salida pedidas | `outs/exercise_XX/` |
| Imágenes propias usadas (si las hay) | `data/` |

> No subáis los pesos de redes (`*.pt`) ni el conjunto CIFAR-10: el `.gitignore` ya los
> excluye. Aunque no es buena práctica subir binarios a Git (para eso existen
> herramientas como DVC), en esta asignatura haremos una excepción con las figuras de
> `outs/`.

## Procedimiento

1. **GitHub Classroom.** Cada estudiante recibe la invitación a la asignación de la
   asignatura (el enlace se publica en eGela cada curso; en 2025-26 fue
   <https://classroom.github.com/a/4xWmw03M>).
2. **Vincula tu cuenta** de GitHub con tu nombre en la lista de estudiantes.
3. **Equipo:** crea o únete a un equipo de **máximo 3 personas**, que debe coincidir con
   vuestro equipo de prácticas. Nómbralo `SSPP_<curso>_GRUPO_XX` (por ejemplo
   `SSPP_2526_GRUPO_07`), donde `XX` es vuestro número de grupo en eGela.
4. **Trabajo continuo:** id subiendo los cambios (*commit* + *push*) según avancéis cada
   práctica. Si trabajáis varios, haced *pull* antes de empezar.
5. **Entrega formal:** al terminar cada práctica, subid a **eGela** un `.zip` con el
   código en la fecha de entrega indicada en el [calendario](calendario.md).
6. **Corrección:** se realiza sobre **GitHub** (el estado del repositorio en la fecha de
   entrega).

## Criterios orientativos

- Los ejercicios funcionan y generan las salidas pedidas en `outs/exercise_XX/`.
- Las respuestas demuestran comprensión de la teoría (no sólo describen el código).
- El código está comentado y es legible.
- Uso correcto de Git (*commits* frecuentes con mensajes descriptivos).

Las prácticas **P6 y P7** son de ampliación: sólo se evalúan si se imparten ese curso
(ver [calendario](calendario.md)).
