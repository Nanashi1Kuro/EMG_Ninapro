from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.seq_hybrid import DualSeqNet, synergy_from_amp


def test_dualseq_forward_shape():
    model = DualSeqNet(n_emg=12, n_imu=12, n_cluster=24, n_classes=12, n_gru=2, n_tf=2)
    model.eval()
    b, c, t = 2, 12, 400
    emg = torch.randn(b, c, t)
    syn = torch.rand(b, c)
    clu = torch.rand(b, 24)
    imu = torch.randn(b, 12)
    with torch.no_grad():
        logits = model(emg, syn, clu, imu)
    assert logits.shape == (b, 12)
    assert torch.isfinite(logits).all()


def test_synergy_from_amp_matches_channel_energy():
    x = np.zeros((4, 12, 30), dtype=np.float32)
    x[:, 3, :] = 2.0
    syn = synergy_from_amp(x)
    assert syn.shape == (4, 12)
    assert np.argmax(syn[0]) == 3
    np.testing.assert_allclose(syn[0, 3], 1.0, atol=1e-5)
