from __future__ import annotations

import numpy as np

from src.fast import cascade_proba, ema_proba, hold_previous, imu_sensor_rms, reject_mask


def test_ema_is_causal_convex_combination():
    p = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    out = ema_proba(p, alpha=0.5)
    np.testing.assert_allclose(out[0], p[0])
    np.testing.assert_allclose(out[1], 0.5 * p[0] + 0.5 * p[1])
    assert out.shape == p.shape


def test_hold_previous_and_reject():
    pred = np.array([1, 2, 3, 4])
    hold = np.array([False, True, False, True])
    out = hold_previous(pred, hold)
    assert list(out) == [1, 1, 3, 3]
    proba = np.array([[0.9, 0.1], [0.4, 0.3]])
    assert list(reject_mask(proba, tau=0.5)) == [False, True]


def test_imu_sensor_rms_36_to_12():
    acc = np.ones((5, 36, 20), dtype=np.float32)
    rms = imu_sensor_rms(acc)
    assert rms.shape == (5, 12)
    np.testing.assert_allclose(rms, 1.0, atol=1e-5)


def test_cascade_uses_fast_when_margin_large():
    p_fast = np.array([[0.8, 0.1, 0.1], [0.4, 0.35, 0.25]], dtype=np.float32)
    p_slow = np.array([[0.2, 0.6, 0.2], [0.1, 0.1, 0.8]], dtype=np.float32)
    out, use_fast = cascade_proba(p_fast, p_slow, margin=0.15)
    assert bool(use_fast[0]) and not bool(use_fast[1])
    np.testing.assert_allclose(out[0], p_fast[0])
    np.testing.assert_allclose(out[1], p_slow[1])
