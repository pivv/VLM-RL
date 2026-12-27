"""Exercise the production DDP route on Gloo, including uneven seat counts."""

from dataclasses import replace

import pytest
import torch

from experiments import mahjong_ppo as ppo
from experiments import mahjong_wu_ddp as ddp
from experiments import mahjong_wu_speed as speed
from experiments.mahjong_counterfactual import Comparison


def test_shares_are_balanced_without_loss():
    counts = [1083000, 1089888]
    schedules = ddp.partitions(counts, 8192, 4096)
    assert [sum(k for k, *_ in s) for s in schedules] == counts
    for left, right in zip(*schedules, strict=True):
        assert left[1:] == right[1:]
        assert left[0] + right[0] <= 4096
    assert sum(row[1] for row in schedules[0] if row[3]) == sum(counts)
    with pytest.raises(ValueError, match="at least"):
        ddp.partitions([1, 500], 128, 64)


@pytest.mark.skipif(
    not torch.distributed.is_gloo_available(), reason="CPU DDP backend unavailable"
)
@pytest.mark.parametrize("mode", ["ppo", "vrpo"])
def test_ddp_update_keeps_uneven_branches_and_adam(monkeypatch, mode):
    monkeypatch.setenv("WU_DEVICE_MINIBATCH", "1")
    policy, args, paths, bank, _ = speed.example(1222, critic_mode=mode)
    if mode == "vrpo":
        assert bank.frozen.shape[1] == 8 and len(bank.schema) == 22
        assert torch.isfinite(bank.frozen).all()
        before = policy.central.action.weight.detach().clone()
    config = ppo.training_config(args)
    sup = {}
    sample = []
    for n in (13, 17):
        sample.extend(speed.repeated(paths, bank, torch.device("cpu"), n, {}, sup))
    if mode == "vrpo":
        b = sample[0].steps[0].obs.bank
        b.rollin = replace(
            b,
            rows=b.rows[:6],
            layouts=b.layouts[:, :21],
            schema=b.schema[:21],
            frozen=torch.cat((b.frozen[:6, :2], torch.arange(6)[:, None]), 1).float(),
            truth=None,
            rewards=None,
            rollin=None,
        )
    # Only rank 0 has a PRISM label. Three tested actions are still one
    # decision in the global denominator and must survive the IPC handoff.
    sup["branch", id(sample[0].steps[0].obs)] = Comparison(
        0, 1, 1200, additional=(Comparison(0, 2, -1800),)
    )
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
    params = [t.detach().clone() for t in policy.parameters()]
    result = ppo.minibatch_update(
        policy,
        opt,
        sample,
        1,
        16,
        args.gae_lambda,
        supervision=sup,
        aux_weight=args.opponent_aux,
        call_weight=args.call_aux,
        branch_weight=args.branch_weight,
        q_weight=args.q_weight,
        microbatch=8,
        ddp_config=config,
        progress=lambda *_a, **_kw: None,
    )
    assert result["ppo_steps"] == 30 and result["ppo_prism_pairs"] == 1
    if mode == "vrpo":
        assert result["vrpo_other_mse"] > 0
        assert result["prism_rollin_rows"] == 6
        assert result["rollin_nonzero_rows"] == 5
        assert result["prism_training_share"] == pytest.approx(7 / 36)
        assert result["rollin_nonzero_rate"] == pytest.approx(5 / 6)
        assert not torch.equal(before, policy.central.action.weight)
    assert result["ppo_timing"]["rank_rows"] == [13, 17]
    assert result["ppo_timing"]["backend"] == "ddp"
    assert result["branch_loss"] > 0 and result["q_gap_loss"] >= 0
    assert {float(v["step"]) for v in opt.state.values()} == {2}
    assert any(
        not torch.equal(a, b) for a, b in zip(params, policy.parameters(), strict=True)
    )
