import hashlib
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from random import Random

import numpy as np
import pytest
import torch

from experiments import mahjong_counterfactual as cf
from experiments import mahjong_ppo as train
from experiments.mahjong_aux_replay import AuxiliaryReplay, Example
from experiments.mahjong_grp import GlobalReward
from experiments.mahjong_parallel import ParallelTables, infer
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import opponents
from vlm_rl.envs.mahjong.env import PublicMove
from vlm_rl.envs.mahjong.policy import MahjongPolicy, encode
from vlm_rl.envs.mahjong.safety import AFTER_RIICHI, RIVER, SAME_CYCLE, tile_safety

from .test_hand_forecast import model
from .test_open_yaku import pon_offer
from .test_riichi_kan import READY, after_riichi, deal


@pytest.fixture(autouse=True)
def deterministic():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(127)
        yield
    torch.set_num_threads(old)


def safety_view():
    o = Table((), 8).observation
    seats = list(o.seats)
    seats[1] = replace(seats[1], discards=(16, 40), called=(True, False), reached=True)
    seats[2] = replace(seats[2], discards=(52,))
    seats[3] = replace(seats[3], discards=(80,))
    history = (
        PublicMove(1, "discard", (16,)),  # called red five
        PublicMove(3, "pon", (16, 18, 19)),
        PublicMove(3, "discard", (80,)),
        PublicMove(1, "riichi", (40,)),
        PublicMove(2, "discard", (52,)),
        PublicMove(1, "discard", (108,)),
    )
    return replace(o, seats=tuple(seats), hand=(17, 53, 81, 109), history=history)


def test_three_types_are_relative_and_public_with_red_five_and_calls():
    o = safety_view()
    codes = tile_safety(o)
    assert codes[0].tolist() == [RIVER, 0, 0]
    assert codes[1].tolist() == [AFTER_RIICHI, RIVER, SAME_CYCLE]
    assert codes[2].tolist() == [0, 0, RIVER]
    assert codes[3, 1] == SAME_CYCLE
    assert not codes[4:].any()
    new = replace(o, history=o.history + (PublicMove(2, "pon", (108, 110, 111)),))
    assert tile_safety(new)[3, 1] == 0
    assert tile_safety(new)[1, 0] == AFTER_RIICHI
    rotated = replace(
        o,
        seat=2,
        seats=o.seats[2:] + o.seats[:2],
        history=tuple(replace(m, seat=(m.seat + 2) % 4) for m in o.history),
    )
    np.testing.assert_array_equal(codes, tile_safety(rotated))


@pytest.mark.parametrize("compact", [False, True])
def test_safety_survives_replay_and_does_not_leak_into_public_waits(compact):
    t = pon_offer(31)
    p = model("forecast_critic", tile_safety=True, public_layers=2, critic_layers=3)
    obs = p.encode(t.observation)
    buf = AuxiliaryReplay(2, 3, compact=compact)
    buf.add(Example(obs, None, np.ones((len(obs.choices), 3), np.int8)))
    restored = AuxiliaryReplay.restore(buf.state_dict())
    row = restored.rows[0]
    if compact:
        from experiments.mahjong_aux_replay import expand

        row = expand(row)
    np.testing.assert_array_equal(row.obs.safety, obs.safety)

    data = p._inputs([obs])
    changed = data[-1].clone()
    changed[:, 0, :] = torch.tensor([1, 2, 3])
    # Inspect the actual risk features supplied to the critic's forecast.
    evidence = []
    p.critic_forecast.risk.register_forward_pre_hook(
        lambda layer, args: evidence.append(args[0])
    )
    with torch.no_grad():
        original = p(data, public_predictions=True)[2]
        current = p((*data[:-1], changed), public_predictions=True)[2]
        torch.testing.assert_close(current, original)
        assert (evidence[-1][0, 0, 6:9] == 0).all()
        assert (evidence[-1][0, 0, 12:15] == 0).all()
        assert (evidence[-1][0, 0, 3:6] > 0).all()  # possible waits
    logits, value = p((*data[:-1], changed))
    value.sum().backward(retain_graph=True)
    assert p.critic_safety.weight.grad.abs().sum() > 0
    assert p.actor_safety.weight.grad is None
    logits[0, 0].backward()
    assert p.actor_safety.weight.grad.abs().sum() > 0


def test_selector_pairs_identical_tile_riichi_and_pass_vs_call():
    t = deal(READY, [33])
    view = t.observation
    encoded = encode(view)
    declare = next(i for i, c in enumerate(view.choices) if c.kind == "riichi")
    name, _, index = cf.contrast(view, encoded, declare, Random(0))
    assert name == "riichi" and view.choices[index].kind == "discard"
    assert view.choices[index].tiles == view.choices[declare].tiles
    assert cf.contrast(view, encoded, index, Random(0))[-1] == declare
    view = pon_offer(31).observation
    assert cf.contrast(view, encode(view), 0, Random(0))[-1] == 1
    assert cf.contrast(view, encode(view), 1, Random(0))[-1] == 0


def test_ron_control_and_pass_use_the_same_wall_and_never_touch_original():
    t = after_riichi(31, north_draw=20)
    old = deepcopy(t)
    p = MahjongPolicy(16, 1)
    o = p.encode(t.observation)
    sel = cf.Selector(5, 1)
    sel.observe(t, o, 1)
    _, root = sel.saved[0]
    assert root.table is not t and root.table.board is root.table._state.board
    np.testing.assert_array_equal(
        t._state.game.mahjong_tiles, root.table._state.game.mahjong_tiles
    )
    labels, counts = {}, Counter()
    cf.evaluate([root], 2, lambda *_: p, infer, labels, counts)
    assert counts["branch_rollouts"] == 4 and counts["branch_steps"] > 4
    assert labels["branch", id(o)].played == 1
    assert t.observation == old.observation == root.table.observation
    t.play(1)
    old.play(1)
    assert t.result == old.result
    # Even with stochastic continuations, identical arms use identical draws.
    twin = replace(root, actions=(0, 0))
    cf.evaluate([twin], 2, lambda *_: p, infer, labels, Counter())
    assert labels["branch", id(o)].gap == 0


def test_uncertain_wins_have_at_most_one_reserved_slot():
    win = after_riichi(20)
    ordinary = Table((), 17)
    obs = encode(win.observation)
    pick = cf.Selector(5, 2)
    pick.observe(win, obs, 1, -0.01)
    assert all(priority < 1 for priority, _ in pick.saved)
    pick.observe(win, obs, 0, -0.01)
    pick.observe(win, obs, 1, -0.7)
    pick.observe(ordinary, encode(ordinary.observation), 0)
    assert len(pick.saved) == 2
    assert sum(priority >= 1 for priority, _ in pick.saved) == 1
    assert pick.saved[-1][1].kind == "tsumo"


def test_pairwise_loss_direction_ties_and_padding():
    x = torch.tensor([[0.0, 0.0, -torch.inf]] * 4, requires_grad=True)
    pairs = [cf.Comparison(0, 1, r) for r in [8000, -4000, 0]] + [None]
    loss = cf.preference_sum(x, pairs)
    loss.backward()
    torch.testing.assert_close(
        x.grad,
        torch.tensor(
            [[0.5, -0.5, 0.0], [-0.25, 0.25, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        ),
    )
    assert cf.preference_sum(x, [None] * 4).item() == 0


@pytest.mark.parametrize("use_grp", [False, True])
def test_same_paths_gae_and_old_logprobs_with_parallel_branches_and_league(
    tmp_path, use_grp
):
    p = MahjongPolicy(16, 1)
    rival = deepcopy(p).eval().requires_grad_(False)
    opts = {"start": "tenpai", "round_rewards": True, "rival": rival}
    if use_grp:
        path = tmp_path / "grp.pt"
        torch.save({"model": GlobalReward().state_dict()}, path)
        opts["grp_checkpoint"] = (
            str(path),
            hashlib.sha256(path.read_bytes()).hexdigest(),
        )
    base, stats = train.play(p, range(2), **opts)
    opts.update(branches_per_match=2, branch_repeats=1, grp_branches=use_grp)
    labels, parallel = {}, {}
    paths, counts = train.play(p, range(2), supervision=labels, **opts)
    with ParallelTables(p, 2) as pool:
        batched, merged = pool.collect(p, range(2), supervision=parallel, **opts)
    assert counts == pytest.approx(merged)
    if use_grp:
        assert counts["grp_boundaries"] == counts["rounds"] - 2
        assert (
            counts.get("branch_grp_predicted", 0) + counts.get("branch_grp_terminal", 0)
            == 8
        )
    assert counts["branch_pairs"] == 4 and counts["branch_rollouts"] == 8
    assert counts["total_env_steps"] == stats["env_steps"] + counts["branch_steps"]
    assert set(labels) <= {("branch", id(s.obs)) for path in paths for s in path.steps}
    assert sorted(c.gap for c in labels.values()) == sorted(
        c.gap for c in parallel.values()
    )

    def signature(paths):
        return sorted(tuple((s.action, s.reward) for s in r.steps) for r in paths)

    assert signature(base) == signature(paths) == signature(batched)
    before = [(s.log_prob, s.value) for r in paths for s in r.steps]
    result = train.minibatch_update(
        p,
        torch.optim.Adam(p.parameters()),
        paths,
        2,
        64,
        0.95,
        supervision=labels,
        branch_weight=0.1,
    )
    assert result["ppo_steps"] == len(before)
    assert np.isfinite(result["branch_loss"]) and result["branch_loss"] > 0
    assert before == [(s.log_prob, s.value) for r in paths for s in r.steps]


def test_safety_never_claims_legal_ron_safe_in_live_play():
    checked = 0
    for seed in range(4):
        from experiments.mahjong_curriculum import defense_table

        t, _ = defense_table(seed, 169)
        while t.phase == "play":
            if t.choices[0].kind == "discard":
                codes = tile_safety(t.observation)
                targets = opponents.discard_targets(t.board, t.observation)
                assert not ((targets[:, 35:] == 1) & (codes.T > 0)).any()
                checked += int((codes == AFTER_RIICHI).any())
            t.play(0)
    assert checked > 0


def test_model_and_early_checkpoint_evaluation_budget(tmp_path):
    import json

    from experiments import mahjong_recipe as recipe

    name = "public_players_forecast_critic"
    cmd = recipe.command(name, "train", experiment="J")
    _, args = train.parse_args(cmd[4:])
    p = MahjongPolicy(
        args.width,
        args.layers,
        architecture=name,
        hand_shape=True,
        opponent_aux=True,
        call_aux=True,
        structured_aux=True,
        opponent_points=True,
        opponent_history=True,
        action_tokens=True,
        yaku_features=True,
        public_layers=args.public_layers,
        critic_layers=args.critic_layers,
        value_head=args.value_head,
        tile_safety=True,
    )
    assert sum(x.numel() for x in p.parameters()) == 1280461
    assert len(p.public_encoder.layers) == 2
    assert len(p.encoder.layers) == 1 and len(p.actor_decoder.decoder.layers) == 3
    assert len(p.critic_encoder.layers) == 3
    assert {
        m.num_heads for m in p.modules() if isinstance(m, torch.nn.MultiheadAttention)
    } == {4}
    job = recipe.command(name, "mahjax", experiment="J", step=8, games=16)
    assert job[:3] == ["bash", "scripts/mahjong_arena.sh", "mahjax"]
    assert job[job.index("--checkpoint") + 1] == str(args.out / "step-0008.pt")
    rows = [
        {
            "iteration": i,
            "kind": "self_play",
            "matches": 8,
            "env_steps": 300,
            "branch_steps": 50,
            "seconds": i * 12,
        }
        for i in range(1, 10)
    ]
    (tmp_path / "metrics.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    assert recipe.at_checkpoint(tmp_path, 8) == {
        "step": 8,
        "seconds": 96,
        "matches": 64,
        "env_steps": 2400,
        "branch_steps": 400,
        "total_env_steps": 2800,
    }
