from __future__ import annotations

import numpy as np

from src.boost import majority_vote


def test_majority_vote_is_causal():
    pred = np.array([1, 1, 2, 2, 2, 3])
    voted = majority_vote(pred, k=3)
    assert voted[0] == 1
    # Window ending at index 4 sees [2,2,2].
    assert voted[4] == 2
    assert len(voted) == len(pred)


def test_majority_vote_ties_break_to_mode():
    pred = np.array([1, 2, 1, 2, 1])
    voted = majority_vote(pred, k=5)
    assert voted[-1] == 1
