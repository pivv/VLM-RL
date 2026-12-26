from types import SimpleNamespace

import pytest
import torch

from experiments import mahjong_pretenpai_probe as probe
from experiments.mahjong_learning import opening, opening_discard
from vlm_rl.envs.mahjong import hand_forecast as hf

from .test_riichi_kan import READY, deal
from .test_t_inputs import policy


def test_only_one_pretenpai_decision_and_no_parameter_updates():
    p = policy("WH").eval().requires_grad_(False)
    obs = [
        p.encode(opening_discard(t)[0])
        for t in (deal(READY, [23]), opening(2026, "one_away"))
    ]
    steps = [SimpleNamespace(obs=o, action=0) for o in (*obs, obs[1])]
    labels = hf.Target(
        (1, 3, 10, 5800, *([0] * len(hf.GOALS))),
        hf.NEVER,
        0,
        (0,) * 34,
        (34,) * 3,
        (5,) * 3,
        finish=(0,) * len(hf.FINISH),
    )
    aux = {("forecast", id(o)): labels for o in obs}
    rows = probe.select([SimpleNamespace(steps=steps)], aux)
    assert len(rows) == 1 and rows[0][0] is obs[1]
    assert len(probe.select([SimpleNamespace(steps=steps)], aux, 1)) == 1
    assert not probe.select([SimpleNamespace(steps=steps)], aux, 2)
    before = p.action_logits(obs)
    result = probe.audit(p, rows)
    assert (
        result["nonzero_quotes"] == 0
        and result["sensitivity"]["settlement"]["mean_abs_points"] == 0
    )
    assert result["mean_grad_norm"]["points"] > 0
    assert result["metrics"]["yaku"]["chiitoitsu"]["eligible"]["candidates"] == 1
    assert all(
        not param.requires_grad and param.grad is None for param in p.parameters()
    )
    assert torch.equal(before, p.action_logits(obs))
    with pytest.raises(RuntimeError, match="inference"), probe.mask(p, "points"):
        pass


def test_draw_does_not_supervise_han_points_or_yaku():
    p = policy("WI").eval().requires_grad_(False)
    o = p.encode(opening_discard(opening(2026, "one_away"))[0])
    label = hf.Target(
        (0, *([-1] * (hf.YAKU.stop - 1))), hf.NEVER, 0, (0,) * 34, (34,) * 3, (5,) * 3
    )
    norms, cos = probe.gradients(p, p._inputs([o]), [0], [label])
    assert norms["points"] == norms["han"] == norms["yaku"] == 0
    assert norms["win"] > 0 and not cos
