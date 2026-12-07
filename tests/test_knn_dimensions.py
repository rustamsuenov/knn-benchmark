import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "research"))
from knn_dimensions import ALGORITHMS, measure  # noqa: E402


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_matches_direct_distance_calculation(algorithm):
    """Сверяем с расстояниями, посчитанными напрямую в NumPy."""
    rng = np.random.default_rng(0)
    X, Q = rng.random((300, 6)), rng.random((20, 6))
    expected = np.sort(np.linalg.norm(Q[:, None] - X[None], axis=2), axis=1)[:, :5]
    found, _ = NearestNeighbors(n_neighbors=5, algorithm=algorithm).fit(X).kneighbors(Q)
    np.testing.assert_allclose(found, expected, atol=1e-6)


def test_measure_returns_row_per_algorithm():
    rows = measure(n=200, d=3, queries=10, repeats=2)
    assert [r["algorithm"] for r in rows] == ALGORITHMS
    assert all(0 < r["query_ms_min"] <= r["query_ms_median"] <= r["query_ms_max"] for r in rows)
