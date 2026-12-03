"""Smoke tests: every practice imports and the exercises with runnable code execute."""

import importlib
import pkgutil
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
MODULES = sorted(
    f"src.{folder.name}.{m.name}"
    for folder in SRC.glob("exercise_0*")
    for m in pkgutil.iter_modules([str(folder)])
)


def test_there_are_eight_practices():
    folders = sorted(p.name for p in SRC.glob("exercise_*"))
    assert folders == [f"exercise_{i:02d}" for i in range(1, 9)]
    assert not list(SRC.glob("*cancel*"))
    for folder in folders:
        assert (SRC / folder / "readme_exercise.md").is_file()


@pytest.mark.parametrize("module", MODULES)
def test_module_imports(module):
    importlib.import_module(module)


@pytest.mark.parametrize("module", [m for m in MODULES if not m.endswith(("model", "_CNN"))])
def test_every_question_has_an_answer_slot(module):
    """Every exercise with a TODO has its own 'Answer:' block for the student."""
    mod = importlib.import_module(module)
    for name, function in getattr(mod, "TESTS", {}).items():
        doc = function.__doc__ or ""
        assert doc.count("TODO") == doc.count("Answer:") >= 1, name


# Exercises with complete code (not only TODOs) that run quickly
RUNNABLE = {
    "src.exercise_01.t00_welcome2python": ["main"],
    "src.exercise_01.t01_load_image": ["main"],
    "src.exercise_01.t01_student_template": ["main"],
    "src.exercise_02.t01_basic_operations": [
        "do_test01",
        "do_test03",
        "do_test04",
        "do_test05",
        "do_test06",
        "do_test08",
        "do_test09",
    ],
    "src.exercise_02.t02_template": ["integrate_espinete"],
    "src.exercise_03.t01_histogram_operations": ["do_test01", "do_test02"],
    "src.exercise_03.t02_grayscale_thresholding": ["do_test05", "do_test06", "do_test07"],
    "src.exercise_03.t03_color_thresholding": [
        "do_test09",
        "do_test10",
        "do_test11",
        "do_test12",
    ],
    "src.exercise_04.t01_spatial_filtering": [
        "do_test_linear_filter_effects",
        "do_test_image_gradient",
        "do_test_canny",
        "do_test_frangi",
    ],
    "src.exercise_04.t02_morphological_filtering": [
        "do_test_binary_morphology_filter_1",
        "do_test_gray_morphology",
    ],
    "src.exercise_05.t01_connectivity": [
        "do_test_image_connectivity_coins",
        "do_test_image_connectivity_ellipse",
        "do_test_image_rice_grains",
        "do_test_image_chickpeas",
    ],
    "src.exercise_05.t02_feature_extraction": ["do_test_image_shapes"],
    "src.exercise_06.t01_unsupervised_classification": ["do_test_kmeans"],
    "src.exercise_06.t02_supervised_classification": ["do_test_knn", "do_test_knn_1"],
    "src.exercise_07.t01_feature_extraction_classification": ["do_test_supervised"],
    "src.exercise_07.t02_feature_extraction_classification": ["do_test_segment_class"],
}


@pytest.mark.parametrize("module,function", [(m, f) for m, fs in RUNNABLE.items() for f in fs])
def test_exercise_runs(module, function):
    getattr(importlib.import_module(module), function)()


def test_histogram_stretching_formula():
    from src.exercise_03.t01_histogram_operations import stretch_histogram

    out = stretch_histogram(np.array([[50.0, 100.0], [150.0, 200.0]]), 10, 110)
    assert out.min() == pytest.approx(10) and out.max() == pytest.approx(110)


def test_small_color_texture_descriptors():
    from src.exercise_07 import t01_feature_extraction_classification as t

    img = (np.random.default_rng(0).random((64, 64, 3)) * 255).astype(np.uint8)
    desc = t.compute_descriptors(img)
    assert desc.shape == (64 // t.STEP, 64 // t.STEP, 6 + 3 * t.N_BINS_LBP)
    seg = t.segment_unsupervised(desc, numclasses=2)
    assert seg.shape == desc.shape[:2]


def test_markdown_links_and_figures_exist():
    """Every image and relative link in the .md files points to an existing file."""
    import re

    broken = []
    for md in [
        REPO_ROOT / "README.md",
        *REPO_ROOT.glob("docs/*.md"),
        *REPO_ROOT.glob("src/*/*.md"),
    ]:
        for target in re.findall(r"\]\(([^)#\s]+)", md.read_text(encoding="utf-8")):
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            if not (md.parent / target).exists():
                broken.append(f"{md.relative_to(REPO_ROOT)} -> {target}")
    assert not broken, broken
