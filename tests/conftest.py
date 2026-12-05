from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


@pytest.fixture
def sine_emg(rng: np.random.Generator) -> np.ndarray:
    """Synthetic 12-channel burst: 1 s at 2 kHz."""
    t = np.arange(2000, dtype=np.float32) / 2000.0
    ch = []
    for i in range(12):
        sig = np.sin(2 * np.pi * (40 + 8 * i) * t)
        ch.append(sig + 0.05 * rng.standard_normal(t.shape))
    return np.stack(ch, axis=1).astype(np.float32)
