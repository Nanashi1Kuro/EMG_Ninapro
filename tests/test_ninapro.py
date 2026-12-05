from __future__ import annotations

import numpy as np

from src.ninapro import (
    FS,
    TEST_REPETITIONS,
    TRAIN_REPETITIONS,
    hudgins_td,
    preprocess_emg,
    split_by_repetition,
    window_emg,
)


def test_window_emg_shape_and_mixed_drop():
    n, c = 1200, 12
    emg = np.ones((n, c), dtype=np.float32)
    labels = np.zeros(n, dtype=np.int16)
    labels[600:] = 1
    reps = np.ones(n, dtype=np.int16)
    win, y, r = window_emg(emg, labels, reps, window_ms=200, step_ms=100, drop_mixed=True)
    assert win.shape[1] == int(0.2 * FS)
    assert win.shape[2] == c
    assert set(y.tolist()) <= {0, 1}
    assert not np.any((y != 0) & (y != 1))
    # 200 ms window that straddles the 600-sample boundary is dropped.
    starts = np.arange(0, n - 400 + 1, 200)
    mixed = sum(1 for s in starts if labels[s] != labels[s + 399])
    assert len(win) == len(starts) - mixed


def test_window_emg_keeps_homogeneous():
    emg = np.zeros((800, 4), dtype=np.float32)
    labels = np.full(800, 3, dtype=np.int16)
    reps = np.full(800, 2, dtype=np.int16)
    win, y, r = window_emg(emg, labels, reps, window_ms=200, step_ms=200, drop_mixed=True)
    assert len(win) == 2
    assert np.all(y == 3)
    assert np.all(r == 2)


def test_hudgins_td_shape_and_rms():
    n, t, c = 5, 400, 12
    x = np.ones((n, t, c), dtype=np.float32)
    feats = hudgins_td(x)
    assert feats.shape == (n, 5 * c)
    rms = feats[:, 4 * c :]
    np.testing.assert_allclose(rms, 1.0, atol=1e-5)
    mav = feats[:, :c]
    np.testing.assert_allclose(mav, 1.0, atol=1e-5)


def test_preprocess_preserves_length(sine_emg):
    y = preprocess_emg(sine_emg)
    assert y.shape == sine_emg.shape
    assert np.isfinite(y).all()


def test_official_repetition_split():
    reps = np.array([1, 2, 3, 4, 5, 6], dtype=np.int16)
    train, test = split_by_repetition(reps)
    assert set(reps[train]) == set(TRAIN_REPETITIONS)
    assert set(reps[test]) == set(TEST_REPETITIONS)
    assert not np.any(train & test)
