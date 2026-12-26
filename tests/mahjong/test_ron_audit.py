import numpy as np
import pytest
import torch

from experiments.mahjong_ron_audit import Metrics, compare, payments
from vlm_rl.envs.mahjong import opponents as op
from vlm_rl.envs.mahjong.constants import PAD_HAND


def test_legal_ron_and_structural_wait_use_identical_discard_subset():
    z = torch.zeros(1, 3, op.SCORE_START)
    y = torch.full_like(z, -1)
    y[0, 0, 0] = 1
    y[0, 0, 1:35] = 0
    y[0, 0, 5] = y[0, 0, 8] = 1
    # A regular five and a red five share a structural wait, but this
    # example includes only the red copy. The eight cannot be ronned.
    faces = torch.zeros(1, PAD_HAND, dtype=torch.long)
    faces[0, :5] = torch.tensor([39, 8, 9, 1, 2])
    safe = torch.zeros(1, 3, PAD_HAND, dtype=torch.bool)
    safe[0, 0, 3] = True
    y[0, 0, 35:39] = torch.tensor([1, 0, 0, 0])
    z[0, 0, 5] = z[0, 0, 8] = 2
    z[0, 0, 35] = 3
    metrics = Metrics()
    compare(metrics, z, y, faces, safe)
    out = metrics.report()
    assert out["same_tiles.wait"]["rows"] == out["legal.ron"]["rows"] == 3
    assert out["same_tiles.wait"]["positive"] == 2
    assert out["legal.ron"]["positive"] == 1
    assert out["pair.wait"] == {"rows": 2, "mean": 0.75}
    assert out["pair.ron"] == {"rows": 2, "mean": 1.0}
    y[0, 0, 37] = 1
    with pytest.raises(ValueError, match="without a matching wait"):
        compare(metrics, z, y, faces, safe)


def test_gross_includes_non_wins_while_conditional_errors_exclude_them():
    data = np.array([[8000, 0.5, 7000, 3500], [0, 0.2, 3000, 600]])
    result = payments([data])
    assert result["gross_observed"] == 4000
    assert result["gross_estimated"] == 2050
    assert result["conditional_mae"] == 1000
    assert result["wins"] == 1
    assert payments([data[1:]]) == {"rows": 1, "wins": 0}
