# Evaluation and submission

## Weight in the course

The Python computer vision practicals account for **40 %** of the course grade. Together
with the advanced sensing practicals (**10 %**) they make up **50 %**.

## No report: the repository is what gets graded

To keep your workload manageable, **no report or lab notebook is required**. The whole
evaluation is based on the code in your GitHub repository:

| What is submitted | Where |
|---|---|
| Completed and commented code (every relevant block explained) | `src/exercise_XX/*.py` |
| Answers to the questions | `Answer:` blocks under each `TODO:` in the code itself |
| Group and members | Header (`Group:` / `Members:`) of each script |
| Requested output figures and images | `outs/exercise_XX/` |
| Your own images, if any | `data/` |

> Do not commit network weights (`*.pt`) or the CIFAR-10 dataset: `.gitignore` already
> excludes them. Although committing binaries to Git is not good practice (tools such as
> DVC exist for that), this course makes an exception for the figures in `outs/`.

## Procedure

1. **GitHub Classroom.** Every student receives the invitation to the course assignment
   (the link is published on eGela every year; in 2025-26 it was
   <https://classroom.github.com/a/4xWmw03M>).
2. **Link your GitHub account** to your name in the student roster.
3. **Team:** create or join a team of **at most 3 people**, matching your lab group. Name
   it `SSPP_<year>_GRUPO_XX` (for example `SSPP_2526_GRUPO_07`), where `XX` is your group
   number on eGela.
4. **Continuous work:** commit and push your changes as you progress through each
   practice. If several of you work on the repository, pull before you start.
5. **Formal submission:** when you finish each practice, upload a `.zip` with the code to
   **eGela** by the deadline given in the [calendar](calendar.md).
6. **Grading:** done on **GitHub** (the state of the repository at the deadline).

## Indicative criteria

- The exercises work and produce the requested outputs in `outs/exercise_XX/`.
- The answers show understanding of the theory (not just a description of the code).
- The code is commented and readable.
- Git is used properly (frequent commits with descriptive messages).

Practices **P6 and P7** are extension material: they are graded only if they are taught
that year (see the [calendar](calendar.md)).
