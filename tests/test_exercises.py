"""Smoke tests: todas las prácticas se importan y los ejercicios con código ejecutable corren."""

import importlib
import pkgutil
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
MODULOS = sorted(
    f"src.{carpeta.name}.{m.name}"
    for carpeta in SRC.glob("exercise_0*")
    for m in pkgutil.iter_modules([str(carpeta)])
)


def test_hay_ocho_practicas():
    carpetas = sorted(p.name for p in SRC.glob("exercise_*"))
    assert carpetas == [f"exercise_{i:02d}" for i in range(1, 9)]
    assert not list(SRC.glob("*cancel*"))
    for carpeta in carpetas:
        assert (SRC / carpeta / "readme_exercise.md").is_file()


@pytest.mark.parametrize("modulo", MODULOS)
def test_importa_modulo(modulo):
    importlib.import_module(modulo)


@pytest.mark.parametrize("modulo", [m for m in MODULOS if not m.endswith(("model", "_CNN"))])
def test_cada_pregunta_tiene_respuesta(modulo):
    """Cada ejercicio con TODO tiene su bloque 'Respuesta:' para el alumno."""
    mod = importlib.import_module(modulo)
    for nombre, funcion in getattr(mod, "TESTS", {}).items():
        doc = funcion.__doc__ or ""
        assert doc.count("TODO") == doc.count("Respuesta:") >= 1, nombre


# Ejercicios con código completo (no sólo TODO) y rápidos de ejecutar
EJECUTABLES = {
    "src.exercise_01.t00_welcome2python": ["main"],
    "src.exercise_01.t01_load_image": ["main"],
    "src.exercise_01.t01_plantilla_estudiante": ["main"],
    "src.exercise_02.t01_operaciones_basicas": [
        "do_test01",
        "do_test03",
        "do_test04",
        "do_test05",
        "do_test06",
        "do_test08",
        "do_test09",
    ],
    "src.exercise_02.t02_plantilla": ["integrar_a_espinete"],
    "src.exercise_03.t01_operaciones_histograma": ["do_test01", "do_test02"],
    "src.exercise_03.t02_umbralizado_niveles_gris": ["do_test05", "do_test06", "do_test07"],
    "src.exercise_03.t03_umbralizado_niveles_color": [
        "do_test09",
        "do_test10",
        "do_test11",
        "do_test12",
    ],
    "src.exercise_04.t01_filtrado_espacial": [
        "do_test_efectos_filtros_lineales",
        "do_test_gradiente_imagen",
        "do_test_canny",
        "do_test_frangi",
    ],
    "src.exercise_04.t02_filtrado_morfologico": [
        "do_test_binary_morphology_filter_1",
        "do_test_gray_morphology",
    ],
    "src.exercise_05.t01_connectivity": [
        "do_test_image_connectivity_coins",
        "do_test_image_connectivity_ellipse",
        "do_test_image_granos_arroz",
        "do_test_image_garbanzos",
    ],
    "src.exercise_05.t02_feature_extraction": ["do_test_image_figuras"],
    "src.exercise_06.t01_unsupervised_classification": ["do_test_kmeans"],
    "src.exercise_06.t02_supervised_classification": ["do_test_knn", "do_test_knn_1"],
    "src.exercise_07.t01_feature_extraction_classification": ["do_test_supervised"],
    "src.exercise_07.t02_feature_extraction_classification": ["do_test_segmentar_clase"],
}


@pytest.mark.parametrize("modulo,funcion", [(m, f) for m, fs in EJECUTABLES.items() for f in fs])
def test_ejercicio_ejecuta(modulo, funcion):
    getattr(importlib.import_module(modulo), funcion)()


def test_histograma_estirado_formula():
    from src.exercise_03.t01_operaciones_histograma import estirar_histograma

    out = estirar_histograma(np.array([[50.0, 100.0], [150.0, 200.0]]), 10, 110)
    assert out.min() == pytest.approx(10) and out.max() == pytest.approx(110)


def test_descriptores_color_textura_pequenos():
    from src.exercise_07 import t01_feature_extraction_classification as t

    img = (np.random.default_rng(0).random((64, 64, 3)) * 255).astype(np.uint8)
    desc = t.calcular_descriptores(img)
    assert desc.shape == (64 // t.STEP, 64 // t.STEP, 6 + 3 * t.N_BINS_LBP)
    seg = t.segment_unsupervised(desc, numclasses=2)
    assert seg.shape == desc.shape[:2]


def test_enlaces_de_figuras_y_documentos_existen():
    """Todas las imágenes y enlaces relativos de los .md apuntan a ficheros existentes."""
    import re

    rotos = []
    for md in [
        REPO_ROOT / "README.md",
        *REPO_ROOT.glob("docs/*.md"),
        *REPO_ROOT.glob("src/*/*.md"),
    ]:
        for destino in re.findall(r"\]\(([^)#\s]+)", md.read_text(encoding="utf-8")):
            if destino.startswith(("http://", "https://", "mailto:")):
                continue
            if not (md.parent / destino).exists():
                rotos.append(f"{md.relative_to(REPO_ROOT)} -> {destino}")
    assert not rotos, rotos
