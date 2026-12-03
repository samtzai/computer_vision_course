"""Ejecución cómoda de los ejercicios desde la terminal o VS Code.

Cada script define un diccionario ``{nombre: función}`` y llama a ``ejecutar``::

    python -m src.exercise_02.t01_operaciones_basicas            # ejecuta los ejercicios por defecto
    python -m src.exercise_02.t01_operaciones_basicas --list     # lista los ejercicios
    python -m src.exercise_02.t01_operaciones_basicas --test do_test04
    python -m src.exercise_02.t01_operaciones_basicas --test all
"""

import argparse
import sys
from collections.abc import Callable, Sequence

from src.utils.viz import es_interactivo


def ejecutar(
    tests: dict[str, Callable[[], object]],
    por_defecto: Sequence[str] | None = None,
    argv: Sequence[str] | None = None,
) -> None:
    """Ejecuta los ejercicios pedidos por línea de comandos (o ``por_defecto``)."""
    parser = argparse.ArgumentParser(description="Ejercicios de la práctica")
    parser.add_argument(
        "--test",
        "-t",
        nargs="+",
        metavar="NOMBRE",
        help="ejercicio(s) a ejecutar (o 'all' para todos)",
    )
    parser.add_argument("--list", "-l", action="store_true", help="lista los ejercicios")
    args = parser.parse_args(argv)

    if args.list:
        for nombre, funcion in tests.items():
            resumen = (funcion.__doc__ or "").strip().splitlines()
            print(f"{nombre:40s} {resumen[0] if resumen else ''}")
        return

    seleccion = args.test or list(por_defecto or tests)
    if seleccion == ["all"]:
        seleccion = list(tests)
    desconocidos = [s for s in seleccion if s not in tests]
    if desconocidos:
        parser.error(f"ejercicio(s) desconocido(s): {desconocidos}. Usa --list")

    for nombre in seleccion:
        print(f"\n===== {nombre} =====")
        tests[nombre]()


def esperar_usuario(mensaje: str = "Pulsa Enter para terminar...") -> None:
    """Pausa sólo si hay terminal interactiva y ventanas (nunca bloquea en tests/servidor)."""
    if sys.stdin is not None and sys.stdin.isatty() and es_interactivo():
        input(mensaje)
