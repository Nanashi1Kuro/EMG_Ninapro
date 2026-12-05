from __future__ import annotations

import numpy as np

from src.seq_hybrid import MAX_TEMPLATES, cluster_features
from src.templates import fit_class_templates, minmax_rows


def test_minmax_rows_bounds():
    x = np.array([[0.0, 2.0, 4.0], [5.0, 5.0, 5.0]], dtype=np.float32)
    y = minmax_rows(x)
    np.testing.assert_allclose(y[0], [0, 0.5, 1.0], atol=1e-6)
    assert np.isfinite(y[1]).all()


def test_fit_class_templates_kmeans_inside_class():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 0.1, size=(40, 6))
    b = rng.normal(3, 0.1, size=(40, 6))
    x = np.vstack([a, b]).astype(np.float32)
    y = np.array([0] * 40 + [1] * 40)
    centers, labs = fit_class_templates(x, y, k_per_class=2)
    assert centers.shape == (4, 6)
    assert sorted(set(labs.tolist())) == [0, 1]
    # Class-0 centres stay near 0, class-1 near 3.
    mu = {int(lab): [] for lab in labs}
    for c, lab in zip(centers, labs):
        mu[int(lab)].append(c.mean())
    assert max(mu[0]) < 1.0
    assert min(mu[1]) > 2.0


def test_cluster_features_fit_only_on_train():
    rng = np.random.default_rng(2)
    syn = rng.random((80, 12)).astype(np.float32)
    y = np.repeat(np.arange(4), 20)
    train = np.zeros(80, dtype=bool)
    train[:60] = True
    clu, centers = cluster_features(syn, y, train, k=2)
    assert clu.shape == (80, MAX_TEMPLATES)
    ref, _ = fit_class_templates(syn[train], y[train], k_per_class=2)
    n = ref.shape[0]
    np.testing.assert_allclose(centers[:n], ref, atol=1e-5)
    # Test rows still get distances; padding stays large.
    assert clu[70:, n:].min() >= 9.0
