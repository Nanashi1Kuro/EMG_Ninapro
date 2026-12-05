from __future__ import annotations

import numpy as np

from src.protocol import (
    FIT_REPETITIONS,
    TEST_REPETITIONS,
    VAL_REPETITIONS,
    dead_channels,
    metrics,
    parse_subjects,
    remap_labels,
    split_masks,
    standardize_channels,
    synergy_from_windows,
)
from src.templates import GROUPS


def test_hand_wrist12_has_twelve_daily_gestures():
    g = GROUPS["hand_wrist12"]
    assert g == list(range(1, 9)) + [13, 14, 15, 16]
    assert len(g) == 12
    assert len(GROUPS["wrist4"]) == 4


def test_split_masks_match_ninapro_protocol():
    reps = np.array([1, 2, 3, 4, 5, 6, 1, 2], dtype=np.int16)
    m = split_masks(reps)
    assert np.array_equal(m["fit"], np.isin(reps, FIT_REPETITIONS))
    assert np.array_equal(m["val"], np.isin(reps, VAL_REPETITIONS))
    assert np.array_equal(m["test"], np.isin(reps, TEST_REPETITIONS))
    assert np.array_equal(m["train"], m["fit"] | m["val"])
    assert not np.any(m["train"] & m["test"])


def test_parse_subjects_ranges():
    assert parse_subjects("1-3,11") == [1, 2, 3, 11]
    assert parse_subjects("7") == [7]


def test_remap_labels_dense():
    y = np.array([13, 16, 13, 14], dtype=np.int16)
    idx, classes = remap_labels(y)
    assert list(classes) == [13, 14, 16]
    assert list(idx) == [0, 2, 0, 1]


def test_standardize_zeros_dead_channels():
    x = np.zeros((20, 4, 50), dtype=np.float32)
    x[:, 1, :] = 2.0
    x[:, 2, :] = np.linspace(-1, 1, 50, dtype=np.float32)
    x_z, mean, std, dead = standardize_channels(x, x[:10])
    assert dead[0]
    assert not dead[2]
    assert np.allclose(x_z[:, 0, :], 0)
    assert np.isfinite(x_z).all()


def test_dead_channels_detects_constant():
    x = np.random.default_rng(0).normal(size=(8, 3, 40)).astype(np.float32)
    x[:, 1, :] = 0
    d = dead_channels(x)
    assert bool(d[1]) and not bool(d[0])


def test_synergy_is_minmax_spatial_profile():
    x = np.zeros((3, 4, 10), dtype=np.float32)
    x[0, 0, :] = 4
    x[0, 1, :] = 0
    syn = synergy_from_windows(x)
    assert syn.shape == (3, 4)
    np.testing.assert_allclose(syn[0].max(), 1.0, atol=1e-5)
    np.testing.assert_allclose(syn[0].min(), 0.0, atol=1e-5)


def test_metrics_include_majority_vote():
    y = np.array([1, 1, 1, 2, 2, 2])
    pred = np.array([1, 2, 1, 2, 1, 2])
    s = metrics(y, pred, vote_k=3)
    assert set(s) >= {"accuracy", "balanced_acc", "accuracy_vote", "balanced_acc_vote"}
    assert 0 <= s["balanced_acc"] <= 1
