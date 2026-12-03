"""Convenient way to run the exercises from the terminal or VS Code.

Each script defines a ``{name: function}`` dictionary and calls ``run``::

    python -m src.exercise_02.t01_basic_operations            # runs the default exercises
    python -m src.exercise_02.t01_basic_operations --list     # lists the exercises
    python -m src.exercise_02.t01_basic_operations --test do_test04
    python -m src.exercise_02.t01_basic_operations --test all
"""

import argparse
import sys
from collections.abc import Callable, Sequence

from src.utils.viz import is_interactive


def run(
    tests: dict[str, Callable[[], object]],
    defaults: Sequence[str] | None = None,
    argv: Sequence[str] | None = None,
) -> None:
    """Run the exercises requested on the command line (or ``defaults``)."""
    parser = argparse.ArgumentParser(description="Exercises of this practice")
    parser.add_argument(
        "--test",
        "-t",
        nargs="+",
        metavar="NAME",
        help="exercise(s) to run (or 'all' to run every exercise)",
    )
    parser.add_argument("--list", "-l", action="store_true", help="list the exercises")
    args = parser.parse_args(argv)

    if args.list:
        for name, function in tests.items():
            summary = (function.__doc__ or "").strip().splitlines()
            print(f"{name:40s} {summary[0] if summary else ''}")
        return

    selection = args.test or list(defaults or tests)
    if selection == ["all"]:
        selection = list(tests)
    unknown = [s for s in selection if s not in tests]
    if unknown:
        parser.error(f"unknown exercise(s): {unknown}. Use --list")

    for name in selection:
        print(f"\n===== {name} =====")
        tests[name]()


def wait_for_user(message: str = "Press Enter to finish...") -> None:
    """Pause only with an interactive terminal and windows (never blocks in tests/servers)."""
    if sys.stdin is not None and sys.stdin.isatty() and is_interactive():
        input(message)
