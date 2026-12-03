import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("ru", Path(__file__).parents[1] / "task1/run_unified.py")
ru = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ru)


def test_alpha_expansion_extends_lower_end_twice_at_most():
    grid = np.logspace(-3, 3, 13)
    a, g, ext, boundary = ru.select_alpha(lambda g: np.log10(g) + 100, grid)
    assert ext == 2 and np.isclose(g.min(), 1e-5) and boundary and np.isclose(a, 1e-5)


def test_alpha_interior_no_extension():
    grid = np.logspace(-3, 3, 13)
    a, g, ext, boundary = ru.select_alpha(lambda g: (np.log10(g) - 0.5) ** 2, grid)
    assert ext == 0 and np.isclose(a, 10 ** 0.5) and not boundary
