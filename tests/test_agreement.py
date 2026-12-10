import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pactlab.agreement import cohen_kappa, raw_agreement


def test_nominal_kappa():
    assert abs(cohen_kappa([1, 1, 0, 0], [1, 0, 0, 0]) - 0.5) < 1e-12


def test_quadratic_kappa_matches_sklearn():
    a, b = [0, 1, 2, 3, 3, 2, 1, 0, 2], [0, 2, 2, 3, 1, 2, 0, 0, 3]
    assert abs(cohen_kappa(a, b, [0, 1, 2, 3], weights="quadratic") - 0.6896551724137931) < 1e-12


def test_undefined_kappa_and_agreement():
    assert cohen_kappa([True, True], [True, True], [False, True]) is None
    assert raw_agreement([True, False], [True, True]) == 0.5
