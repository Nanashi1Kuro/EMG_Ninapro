from __future__ import annotations

from pathlib import Path

import pytest

from src.ninapro import processed_dir

PARQUET = processed_dir() / "stage_results.parquet"


@pytest.mark.skipif(not PARQUET.exists(), reason="stage_results.parquet not built yet")
def test_article_methods_present_on_hand_wrist12():
    import pandas as pd

    df = pd.read_parquet(PARQUET)
    sub = df[df.group == "hand_wrist12"]
    needed = {"lda_td_imu_ema", "mlp_td_imu_ema", "acc_xgb_ema", "dual_gru_tf_ema"}
    assert needed <= set(sub.method)
    for method in needed:
        n = sub[sub.method == method].subject.nunique()
        assert n == 11, f"{method} has {n} subjects"


@pytest.mark.skipif(not PARQUET.exists(), reason="stage_results.parquet not built yet")
def test_chance_level_beaten():
    import pandas as pd

    df = pd.read_parquet(PARQUET)
    row = df[(df.group == "hand_wrist12") & (df.method == "lda_td_imu_ema")]
    assert row.balanced_acc.mean() > 1 / 12 + 0.3
