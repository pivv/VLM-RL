"""Paired PRISM labels must respect the live predictor's target definitions."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments import mahjong_ppo as ppo
from experiments import mahjong_wu_args as options
from experiments import mahjong_wu_prism as prism
from experiments.mahjong_counterfactual import Comparison
from vlm_rl.envs.mahjong import wu_link
from vlm_rl.envs.mahjong import wu_trial_loss as aux
from vlm_rl.envs.mahjong.opponents import Responses

from .test_wu_ftt import setup
from .test_wu_scale import build, cli


def test_placement_clean_resume_preserves_older_audit_rates(monkeypatch):
    fresh = setup("--ftt-model")
    assert fresh["placement_outcomes"] and not any(
        fresh[k] for k in options.EVENT_RATES
    )
    old = dict(fresh, **options.EVENT_RATES)
    resumed = options.settings(cli("--ftt-model"), 2, old, completed=123)
    assert not any(resumed[k] for k in options.EVENT_RATES)
    prior, new = (ppo.training_config(build(cfg)) for cfg in (old, resumed))
    assert ppo.compatible_resume(prior, new, completed=123)
    assert {k: v for k, v in prior.items() if k not in options.EVENT_RATES} == new
    resumed["event_history"] = options.event_history(old, resumed, 123)
    assert options.rates_at(resumed, 116) == (0.01, 0.05, 0.02)
    assert options.rates_at(resumed, 124) == (0.0, 0.0, 0.0)
    assert options.event_history(resumed, resumed, 123) == resumed["event_history"]
    assert options.event_history(resumed, resumed, 150) == resumed["event_history"]
    with pytest.raises(ValueError):
        options.settings(
            cli("--ftt-model", "--event-mask", "0.07"), 2, old, completed=123
        )
    monkeypatch.delenv("WU_PRISM_RESPONSE_WEIGHT", raising=False)
    assert prism.response_weight() == 0.1
    monkeypatch.setenv("WU_PRISM_RESPONSE_WEIGHT", "0")
    assert prism.response_weight() == 0
    with pytest.raises(ValueError):
        prism.response_weight(float("nan"))


def test_trial_native_relative_seats_censoring_and_draws():
    # The source at slot 0 declares as seat 3. Its rivals are 0, 1, 2.
    pool = SimpleNamespace(cuda=False, states=np.zeros((2, 800), np.int32))
    pre, post = pool.states
    pre[4:8] = [230, 250, 250, 270]
    pre[9] = 17
    pre[17:20] = [3, 1, 2]
    pre[152] = 2
    wu_link.begin_trials(pool, [0])
    post[4:8] = [310, 250, 250, 180]
    post[22:24] = [1, 8]
    post[258:260] = [0, 3]
    post[270:274] = [80, 0, 0, -80]
    post[533] = 1
    post[544] = 2 + (3 << 12)

    def finish():
        return wu_link.finish_trials(pool, torch.tensor([1]))[1][0]

    direct = finish()
    assert direct[16:18].tolist() == [1, 1]
    assert (direct[4:13] == -1).all()
    assert (direct[44:47] == -1).all()
    post[533] = 3
    post[546] = 6
    post[548] = 1 + (3 << 12)
    later = finish()
    assert later[4:10].tolist() == [1, 0, 0, 0, 0, 0]
    assert later[10:13].tolist() == [80, -1, -1]
    assert later[18:21].tolist() == [1, -1, -1]
    assert later[35:38].tolist() == [1, 0, 0]
    post[259] = 0
    post[270:274] = [80, -20, -20, -40]
    draw = finish()
    assert draw[44:47].tolist() == [1, 0, 0]
    assert draw[29:32].tolist() == [40, -1, -1]
    assert draw[38:41].tolist() == [80, -1, -1]
    assert draw[32:35].tolist() == [1, -1, -1]


def test_discard_classes_and_meld_options_use_existing_logits():
    inputs = [None] * 9
    inputs[0] = torch.zeros(1, 8)
    inputs[0][0, 5] = 1
    inputs[1] = torch.zeros(1, 14, 8)
    inputs[1][0, 0, 7] = 1
    inputs[2] = torch.zeros(1, 9, 11)
    inputs[2][0, :3, 0] = 1
    inputs[2][0, :3, 2] = torch.tensor([1, 2, 3])
    inputs[7] = torch.zeros(1, 3, 232)
    inputs[7][0, :, 0] = torch.tensor([1, 2, 3])
    inputs[7][0, :, 15] = torch.tensor([1, 2, 0])
    inputs[7][0, :, 16] = 1
    inputs[8] = torch.zeros(1, 14, 3)
    inputs[8][0, 1, 0] = 1
    profiles = SimpleNamespace(
        call_ids=torch.tensor([[5, 6, 7, 8]]),
        matchup_logits=torch.randn(1, 3, 8, 23, requires_grad=True),
    )
    t = torch.full((1, 9, 1, 47), -1, dtype=torch.short)
    t[0, :, 0, 16] = torch.tensor([8, 8, 8, 1, 2, 3, 4, 5, 2])
    t[0, :, 0, 17] = torch.arange(1, 10)
    chosen, groups = aux.select(profiles, inputs, torch.tensor([0]), t)
    assert groups.tolist() == [[2, 3, 0, 1, 4, 5, 6, 7, -1]]
    torch.testing.assert_close(
        chosen[0, :8], profiles.matchup_logits[0, :, groups[0, :8]].transpose(0, 1)
    )
    zero = aux.auxiliary(
        profiles, inputs, torch.full((1, 1251), -1), torch.tensor([0]), t, 0.1
    )
    sum(zero.values()).backward()
    assert not profiles.matchup_logits.grad.any()


def test_trial_loss_private_scale_matches_observed_and_repeated_walls():
    profiles = SimpleNamespace(
        response_logits=torch.zeros(1, 3, 2, 8),
        call_ids=torch.zeros(1, 1),
        matchup_logits=torch.randn(1, 3, 2, 23, requires_grad=True),
    )
    t = torch.full((1, 2, 1, 47), -1, dtype=torch.short)
    t[..., 3] = 1
    t[0, :, 0, 16] = torch.tensor([0, 1])
    t[..., 4:10] = 0
    t[..., 24] = 0
    t[..., 44:47] = 0
    dst = t[0, 1, 0]
    dst[4] = 1
    dst[10] = 80
    dst[18] = 1
    dst[:3] = torch.tensor([0, 1, 2])
    dst[13:16] = torch.tensor([2, 1, 0])
    dst[41:44] = torch.tensor([1, 0, 0])
    label = torch.full((1, wu_link.WIDTH), -1, dtype=torch.short)
    label[0, 1207:1251] = dst[:44]
    label[0, 1103:1112:3] = dst[44:47]
    live = Responses.losses(profiles, label)
    target = sum(v for k, v in live.items() if k not in ("stance", "declaration"))
    z = profiles.matchup_logits.transpose(1, 2)
    groups = torch.tensor([[0, 1]])
    prev = torch.ones(1, 3, dtype=torch.bool)
    parts = aux.losses(z, groups, t, prev, 0.1, torch.tensor([0]))
    torch.testing.assert_close(parts["prism_response"], target * 0.08)
    assert parts["prism_response_gap"] > 0
    # More walls or multiple cuts of the same kind do not amplify the loss.
    ix = [0, 1, 1]
    repeated = aux.losses(
        z[:, ix],
        groups[:, ix],
        t[:, ix].repeat(1, 1, 3, 1),
        prev,
        0.1,
        torch.tensor([0]),
    )
    for k in parts:
        torch.testing.assert_close(repeated[k], parts[k])
    assert sum(aux.losses(z, groups * 0, t, prev, 0.1, torch.tensor([0])).values()) == 0
    parts["prism_response"].backward()
    assert not profiles.matchup_logits.grad[:, :, 0].any()
    assert profiles.matchup_logits.grad[0, 0, 1, 0] < 0


def test_oracle_selected_only_matched_differences_on_jointly_observed_walls():
    t = np.full((2, 2, 47), -1, np.int16)
    t[:, :, 16] = [0, 1]
    t[0, :, 4] = [0, 1]
    # Immediate deal-in on one side makes the second wall unpaired.
    t[1, 0, 4] = 1
    pair = Comparison(
        0, 1, 100, "vrpo_policy_gap", rank_trials=(1, 2), response_trials=t.tobytes()
    )
    trials = aux.bank([pair], "cpu")
    assert trials[0].eq(-1).all()
    assert trials[1, 1, :, 4].tolist() == [1, -1]
    prev = torch.zeros(1, 3, dtype=torch.bool)
    z = torch.zeros((1, 2, 3, 23), requires_grad=True)
    parts = aux.losses(
        z, torch.tensor([[0, 1]]), trials[1:], prev, 0.1, torch.tensor([0])
    )
    assert parts["prism_response"] == 0
    assert parts["prism_response_gap"].item() == pytest.approx(0.002)
    sum(parts.values()).backward()
    assert z.grad[0, 1, 0, 0] < 0 < z.grad[0, 0, 0, 0]
    assert z.grad.count_nonzero() == 2


def test_sparse_trial_indices_follow_bucket_shuffle_and_empty_batches(monkeypatch):
    from vlm_rl.envs.mahjong.wu_minibatch import DeviceBatches
    from vlm_rl.envs.mahjong.wu_rollout import Bank, Row

    monkeypatch.setenv("WU_BUCKETS", "1")
    n = 27
    rows = np.zeros((n, 7), dtype=np.int64)
    rows[:, 0] = np.arange(n) * 32
    rows[:, 2] = np.where(np.arange(n) % 2, 16, 31)
    bank = Bank(
        torch.zeros(n * 32, dtype=torch.int32),
        rows,
        np.array([[1, 31]]),
        [(torch.float32, torch.float32, (1,)), (torch.float32, torch.float32, ())],
    )
    plan = DeviceBatches(
        [SimpleNamespace(obs=Row(bank, i)) for i in reversed(range(n))],
        torch.device("cpu"),
        labels=False,
    )
    index = torch.arange(n, dtype=torch.int32) % 6 == 1
    seen = []
    for ids, _, _, _, _, _, local in plan.epoch(8, 3, sparse=index):
        assert torch.equal(local, index[ids].nonzero().flatten())
        seen.extend(ids.tolist())
    assert sorted(seen) == list(range(n))


@pytest.mark.parametrize("ids", [[4, 1, 0], [1, 2]])
def test_rank_and_response_banks_keep_shard_row_order_and_zero_sentinel(ids):
    from experiments import mahjong_wu_ddp as ddp

    plan = SimpleNamespace(device=torch.device("cpu"), reviews=None)
    shard = SimpleNamespace(
        rows=torch.tensor(ids)[:, None],
        bank=SimpleNamespace(data=torch.empty(1), truth=None, rollin=None),
    )
    index = torch.tensor([2, 0, 0, 1, 3], dtype=torch.int32)
    tables = {
        "rank_trials": torch.arange(8).reshape(4, 2),
        "response_trials": torch.arange(4 * 2 * 2 * 47).reshape(4, 2, 2, 47),
    }
    _, result = ddp.local_plan(plan, shard, [], dict(rank_index=index, **tables))
    for key, source in tables.items():
        assert len(result[key]) == 1 + index[ids].count_nonzero()
        assert torch.equal(result[key][result["rank_index"]], source[index[ids]])


def test_real_choice_can_be_second_or_absent_from_a_defense_pair():
    groups = torch.tensor([[0, 1]])
    t = torch.full((1, 2, 1, 47), -1, dtype=torch.short)
    t[..., 3] = 1
    t[..., 16] = 1
    t[..., 4] = 0
    prev = torch.zeros(1, 3, dtype=torch.bool)
    for actual in (1, 2):
        z = torch.zeros(1, 2, 3, 23, requires_grad=True)
        aux.losses(z, groups, t, prev, 0.1, torch.tensor([actual]))[
            "prism_response"
        ].backward()
        assert z.grad[0, 0, 0, 0] > 0
        assert (z.grad[0, 1, 0, 0] > 0) == (actual == 2)
