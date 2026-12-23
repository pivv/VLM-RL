from collections import Counter
from copy import deepcopy
from dataclasses import replace
from random import Random

import pytest
import torch

from experiments.dalmuti import DalmutiTransformer, load_policy
from experiments.dalmuti_attention import TableAttention, encode_rows
from experiments.dalmuti_compare import DecisionEnv, collect, update_policy
from experiments.dalmuti_match import matches, stats
from experiments.dalmuti_rank_penalty import attach_hand_pool
from vlm_rl.envs.dalmuti import PASS, DalmutiEnv, DalmutiGame
from vlm_rl.rollout import PolicyStep, Rollout


@pytest.fixture(scope="module", autouse=True)
def limited_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize("players", range(4, 9))
def test_history_and_card_counting_at_each_decision(players):
    for stripped in [False, True] if players <= 5 else [False]:
        g = DalmutiGame(players, seed=21, stripped=stripped)
        rng = Random(147)
        expected = []
        while g.turn is not None:
            seat = g.turn
            obs = g.observe(seat)
            _, counts, hand, history, actions = encode_rows(obs)
            relative = g.order[g.order.index(seat) :] + g.order[: g.order.index(seat)]
            assert len(hand) == len(g.hands[seat]) and len(actions) == len(g.choices)
            unseen = Counter(c for p in relative[1:] for c in g.hands[p])
            assert [round(r[8] * 12) for r in counts] == [
                unseen[r] for r in range(1, 14)
            ]
            assert len(history) == 1 + len(expected)
            for row, (who, cards, after, lead, passed) in zip(
                history[1:], expected, strict=True
            ):
                assert row[0] == cards[0] and relative[row[2] - 1] == who
                assert round(row[13] * 14) == len(cards)
                assert row[14] * 2 == cards.count(13) and row[15] * 20 == after
                assert bool(row[16]) == lead
                assert [int(s in passed) for s in relative] == row[5 : 5 + players]
            ix = rng.randrange(len(g.choices))
            action = g.choices[ix]
            if action == PASS:
                expected[-1][-1].add(seat)
            elif action.kind == "play":
                expected.append(
                    (
                        seat,
                        action.cards,
                        len(obs.hand) - len(action.cards),
                        not obs.table,
                        set(),
                    )
                )
            g.play(ix)


@pytest.mark.parametrize("arch", ["unified", "split"])
def test_padding_candidate_order_and_hand_permutation(arch, tmp_path):
    m = TableAttention(arch, 32, 2).eval()
    a = DalmutiEnv(4).reset(2)
    env = DalmutiEnv(8)
    b = env.reset(3)
    for _ in range(9):
        b = env.step(0).observation
    rotated = replace(a, hand=a.hand[::-1], choices=a.choices[::-1])
    with torch.inference_mode():
        base, v = m(m._inputs([a]))
        torch.testing.assert_close(v, m.critic(m.encode(m._inputs([a]))).squeeze(-1))
        logits, vs = m(m._inputs([a, b, rotated]))
    count = len(a.choices)
    torch.testing.assert_close(logits[0, :count], base[0])
    torch.testing.assert_close(logits[2, :count].flip(0), base[0])
    torch.testing.assert_close(vs[[0, 2]], v.expand(2))
    assert torch.isneginf(logits[1, len(b.choices) :]).all()
    assert torch.isfinite(vs).all()
    torch.save({"attention": m.config, "model": m.state_dict()}, tmp_path / "table.pt")
    loaded = load_policy(tmp_path / "table.pt")
    torch.testing.assert_close(loaded(loaded._inputs([a]))[0], base)


def test_forced_pass_wrapper_preserves_points_and_choice_states():
    for seed in range(8):

        def play(env, seed=seed):
            obs = env.reset(seed)
            path = []
            while True:
                if obs.choices != (PASS,):
                    path.append(obs)
                outcome = env.step(0)
                if outcome.done:
                    return path, outcome.reward
                obs = outcome.observation

        assert play(DalmutiEnv()) == play(DecisionEnv())


def test_entire_deal_with_only_forced_passes():
    # Reproduce the 27 forced passes in deal 12976 (Decoder 202, update 1278).
    # Replies are indexed by observation so snapshot replay gets the same moves.
    # fmt: off
    moves = iter([
        21, 2, 17, 4, 5, 0, 1, 16, 1, 2, 0, 1, 4, 5, 2, 0,
        1, 3, 0, 2, 1, 3, 3, 2, 1, 1, 1, 0, 0, 0, 1, 0,
        1, 1, 5, 1, 3, 1, 0, 6, 1, 3, 3, 2, 1, 0, 4, 2,
        1, 3, 3, 1, 1, 1, 4, 1, 2, 1, 1, 2, 1, 1, 1, 1,
    ])
    # fmt: on
    replies = {}

    def replay(obs, rng):
        if obs not in replies:
            replies[obs] = 0 if len(obs.choices) == 1 else next(moves)
        return replies[obs]

    full = DalmutiEnv(8, opponent=replay)
    first = obs = full.reset(12976)
    for _ in range(27):
        assert obs.choices == (PASS,)
        end = full.step(0)
        obs = end.observation
    assert end.terminated and end.reward == 0
    assert next(moves, None) is None
    env = DecisionEnv(8, opponent=replay)
    assert env.reset(12976) == first
    before = env.snapshot()
    assert env.step(0) == end
    assert env.restore(before) == first
    assert env.step(0) == end
    forced = PolicyStep(first, 0, 0.0, 0.0, 1.0, slot=2)
    assert update_policy(None, None, [Rollout((forced,), 0, True, False)], 1) == 0


def test_hand_sum_counts_duplicates_and_ignores_masked_or_non_hand_tokens():
    # [CLS, two game/seat tokens, one rank, three cards, table]
    mem = torch.full((2, 8, 2), 123.0)
    mem[:, 4:7] = torch.tensor([1.0, -2.0])
    mem[1, 5:7] = 999
    mask = torch.zeros((2, 8), dtype=torch.bool)
    mask[1, 5:7] = True
    mem.requires_grad_()
    pooled = TableAttention.hand_sum(mem, mask, (2, 1, 3, 1, 2))
    torch.testing.assert_close(pooled, torch.tensor([[3.0, -6.0], [1.0, -2.0]]))
    pooled.sum().backward()
    expected = torch.zeros_like(mem)
    expected[0, 4:7] = expected[1, 4] = 1
    torch.testing.assert_close(mem.grad, expected)


@pytest.mark.parametrize("arch", ["unified", "split"])
@pytest.mark.parametrize("mode", ["actor", "critic", "both"])
def test_hand_pool_zero_start_selective_effects_and_checkpoint(arch, mode, tmp_path):
    torch.manual_seed(962)
    model = TableAttention(arch, 16, 2, play_features=True).eval()
    large = DalmutiEnv(4).reset(2)
    small = DalmutiEnv(8).reset(3)
    obs = [large, small]
    x = model._inputs(obs)
    old_logits, old_value = model(x)
    old_cls = model.encode(x)
    assert "hand_pool" not in model.config
    model.add_hand_pool(mode)
    assert model.config["hand_pool"] == mode
    torch.testing.assert_close(model(x), (old_logits, old_value), rtol=0, atol=0)
    with pytest.raises(ValueError):
        model.add_hand_pool("both")
    with torch.no_grad():
        for layer in (model.actor_hand, model.critic_hand):
            if layer is not None:
                layer.weight.normal_(std=0.03)
    logits, value = model(x)
    assert torch.equal(value, old_value) == (mode == "actor")
    assert torch.equal(logits.softmax(1), old_logits.softmax(1)) == (mode == "critic")
    torch.testing.assert_close(model.encode(x), old_cls)
    for i, o in enumerate(obs):
        single, v = model(model._inputs([replace(o, hand=o.hand[::-1])]))
        torch.testing.assert_close(logits[i, : len(o.choices)], single[0])
        torch.testing.assert_close(value[i], v[0])
        assert logits[i, len(o.choices) :].isneginf().all()
    path = tmp_path / "pooled.pt"
    torch.save({"attention": model.config, "model": model.state_dict()}, path)
    torch.testing.assert_close(load_policy(path)(x), (logits, value), atol=0, rtol=0)


def test_ppo_trains_both_projections_and_preserves_old_adam_state():
    torch.manual_seed(312)
    model = TableAttention("split", 16, 2).eval()
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    update_policy(model, opt, collect(model, 1, 2, skip_passes=True), 2, epochs=1)
    moments = opt.state[model.critic.weight]["exp_avg"].clone()
    attach_hand_pool(model, opt, "both")
    torch.testing.assert_close(opt.state[model.critic.weight]["exp_avg"], moments)
    assert [id(p) for p in opt.param_groups[0]["params"]] == [
        id(p) for p in model.parameters()
    ]
    update_policy(model, opt, collect(model, 3, 2, skip_passes=True), 2, epochs=1)
    for head in (model.actor_hand, model.critic_hand):
        assert head.weight.grad.norm() > 0
        assert head.weight.norm() > 0
        assert opt.state[head.weight]["step"] == 1
    assert opt.state[model.critic.weight]["step"] == 2


def test_from_scratch_initial_actions_and_rng_match_for_all_pooling_modes():
    observations = [DalmutiEnv(n).reset(100 + n) for n in range(4, 9)]
    for mode in ("none", "actor", "critic", "both"):
        torch.manual_seed(201)
        policy = TableAttention("split", 16, 2, hand_pool=mode).eval()
        state = torch.get_rng_state()
        decisions = policy.act_batch(observations)
        if mode == "none":
            initial = state
            baseline = decisions
        else:
            assert torch.equal(state, initial)
            assert decisions == baseline


@pytest.mark.parametrize("arch", ["unified", "split"])
def test_ppo_microbatch_gradient_and_legal_logp(arch):
    torch.manual_seed(73)
    m = TableAttention(arch, 16, 2).eval()
    copy = deepcopy(m)
    paths = collect(m, 31, 3, skip_passes=True)
    steps = [step for path in paths for step in path.steps]
    lp, _, _ = m.evaluate([s.obs for s in steps], [s.action for s in steps])
    torch.testing.assert_close(
        lp, torch.tensor([s.log_prob for s in steps]), atol=2e-5, rtol=1e-5
    )
    for model, size in [(m, 1), (copy, 3)]:
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        update_policy(model, optimizer, paths, size, epochs=1)
        assert model.actor[-1].weight.grad.norm() > 0
        assert model.critic.weight.grad.norm() > 0
    for p, q in zip(m.parameters(), copy.parameters(), strict=True):
        torch.testing.assert_close(p, q, atol=1e-5, rtol=1e-5)


def test_series_retention_counts_wins_not_initial_rank():
    bot = DalmutiTransformer().eval()
    tables = matches(bot, bot, [(1, 4, 0), (8, 4, 3)], 3)
    for t in tables:
        assert len(t.places) == 4
        assert sum(4 - p for p in t.places[1:]) == t.game.scores[t.learner]
    tables[0].places = [1, 2, 1, 1]
    tables[1].places = [4, 1, 2, 1]
    report = stats(tables)
    assert report["defenses"] == 2
    assert report["defend_after_win"] == 0.5
    assert report["first_from_top"] == 0 and report["promoted_from_bottom"] == 1
    assert report["swept_from_top"] == 0
    assert report["non_top_starts"] == 1
    assert report["reached_first_by_hand"] == [1, 1, 1]
    tables[1].places = [4, 3, 1, 2]
    assert stats(tables)["reached_first_by_hand"] == [0, 1, 1]
    assert stats(tables[:1])["reached_first_by_hand"] == [None] * 3


@pytest.mark.parametrize("opponents", ["random", "league"])
def test_resume_preserves_adam_and_sampling(tmp_path, monkeypatch, capsys, opponents):
    from experiments import dalmuti_compare

    def run(path, updates, *extra):
        monkeypatch.setattr(
            "sys.argv",
            [
                "compare",
                "unified",
                "--out",
                str(path),
                "--updates",
                str(updates),
                "--width",
                "16",
                "--layers",
                "2",
                "--threads",
                "1",
                "--evaluate",
                "2",
                "--episodes",
                "2",
                "--opponents",
                opponents,
                "--snapshot-every",
                "1",
                "--skip-passes",
                "--interval",
                "1",
                *extra,
            ],
        )
        dalmuti_compare.main()
        return path / f"unified-16x2-128-{updates}.pt"

    full = run(tmp_path / "full", 2)
    partial = run(tmp_path / "part", 1)
    resumed = run(tmp_path / "part", 2, "--resume", str(partial))
    a, b = (
        torch.load(f, weights_only=True, map_location="cpu") for f in (full, resumed)
    )
    assert torch.equal(a["rng"], b["rng"])
    if opponents == "league":
        assert list(b["league"]["models"]) == [0, 1, 2]
        for g, model in a["league"]["models"].items():
            for key, value in model.items():
                assert torch.equal(value, b["league"]["models"][g][key])
    for key in a["model"]:
        assert torch.equal(a["model"][key], b["model"][key])


def test_strategy_probe_measures_only_available_choices():
    from experiments.dalmuti_probe import evaluate, sample_states

    groups = sample_states(5)
    assert all(len(obs.choices) > 1 for obs in groups["voluntary_pass"])
    assert all(not obs.table for obs in groups["multi_lead"])
    model = TableAttention("unified", 16, 2).eval()
    torch.nn.init.zeros_(model.actor[-1].weight)
    report = evaluate(model, groups)
    expected = sum(1 / len(o.choices) for o in groups["voluntary_pass"]) / 5
    assert report["voluntary_pass"] == pytest.approx(expected)
    assert 0 < report["multi_lead"] < 1
    assert 1 <= report["tax_natural_rank"] <= 12


def test_jester_metric_is_conditional_and_excludes_wild_cards():
    from experiments.dalmuti_probe import evaluate
    from vlm_rl.envs.dalmuti import JESTER, Action

    obs = DalmutiEnv(6).reset(4)
    tax = replace(
        obs,
        hand=(2, 10, JESTER),
        choices=(Action("tax", (2, JESTER)), Action("tax", (2, 10))),
    )
    other = replace(obs, hand=(8,), choices=(Action("tax", (8,)),))
    model = TableAttention("split", 16, 2).eval()
    torch.nn.init.zeros_(model.actor[-1].weight)
    report = evaluate(model, {"tax": [tax, other]})
    assert report["tax_with_jester"] == 1
    assert report["give_jester_when_held"] == pytest.approx(0.5)
    assert report["tax_natural_rank"] == pytest.approx((2 + 5 + 8) / 2.5)
    assert evaluate(model, {"tax": [other]})["give_jester_when_held"] is None


def test_league_selector_and_astra_boundary():
    import json

    from experiments.astra_options import validate
    from experiments.dalmuti_audit import (
        coverage,
        normalized,
        preview,
        probe,
        shortlist,
    )
    from experiments.dalmuti_league import League

    model = TableAttention("unified", 16, 2).eval()
    torch.nn.init.zeros_(model.critic.weight)
    torch.nn.init.zeros_(model.critic.bias)
    league = League(2)
    league.publish(0, model)
    league.publish(1, model)
    torch.manual_seed(921)
    raw = collect(model, 10, 2, skip_passes=True, league=league, save_states=True)
    paths = list(map(normalized, raw))
    pairs, _ = shortlist(paths, 1, seed=5)
    s, random = pairs[0]
    neighborhoods = coverage(model, paths, pairs)
    assert neighborhoods[s]["missing_fraction"] is None
    assert neighborhoods[s]["matching_neighbors"] < 32
    assert (
        s.episode == random.episode
        and s.b != random.b
        and s.t - s.b == random.t - random.b
    )
    assert len(paths[s.episode].rollout.steps) > s.t
    row = probe(model, league, paths[s.episode], s, 2, 932)
    assert row == probe(model, league, paths[s.episode], s, 2, 932)
    case = row["case"]
    assert len(case["trajectory"]) <= 3
    body = preview(case)
    assert "blackjack" not in str(body).lower()
    assert "alternative" not in body["input"] and "control" not in body["input"]
    assert not body["store"] and json.loads(body["input"])["cases"][0]["id"] == 0
    index = case["candidate"]
    decision = case["trajectory"][index]
    result = {
        "id": 0,
        "b": index,
        "first": decision["played"],
        "goal": "finish",
        "handoff": "clear",
    }
    validate("window", [case], [result])
    result["first"] = "illegal"
    with pytest.raises(ValueError, match="illegal branch"):
        validate("window", [case], [result])


def test_balancing_uses_distinct_deals_and_nonterminal_values():
    from experiments.dalmuti_audit import shortlist
    from vlm_rl.rollout import Original, PolicyStep, Rollout

    obs = DalmutiEnv(4).reset(10)
    step = PolicyStep(obs, 0, 0, 0, 0.1)
    sample = Original(Rollout((step,) * 12, 0, True, False), (), 12)
    pairs, _ = shortlist([sample] * 4, 3, 11, balance_windows=True)
    assert {c.t - c.b for c, _ in pairs} == {2, 4, 8}
    assert len({c.episode for c, _ in pairs}) == 3
    assert all(c.t < 12 and other.t < 12 for c, other in pairs)
    assert not shortlist([sample], 0, 11)[0]
