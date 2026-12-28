"""Actor robustness, public-only event estimates and delayed WU labels."""

from types import SimpleNamespace

import pytest
import torch

from experiments import mahjong_ppo as ppo
from experiments import mahjong_wu_args as options
from experiments.mahjong_mixed import policy_from_config
from vlm_rl.envs.mahjong import event_forecast as ef
from vlm_rl.envs.mahjong import hand_forecast as hf
from vlm_rl.envs.mahjong.constants import PAD_HAND, YAKUS
from vlm_rl.envs.mahjong.discard_calls import DiscardCalls, probabilities
from vlm_rl.envs.mahjong.opponent_tiles import TileReader
from vlm_rl.envs.mahjong.policy import KINDS
from vlm_rl.envs.mahjong.response_decoder import GROUP, OFFSET

from .test_grouped_responses import chi_table
from .test_wu_scale import build, cli


def test_neighbor_edges_red_and_overlap_gradient():
    reader = TileReader(32, KINDS)
    events = torch.zeros((1, 7, 12), dtype=torch.long)
    events[0, :, 0] = reader.discard
    events[0, :, 1] = torch.tensor([5, 39, 9, 10, 28, 0, 5])
    events[0, 1, 0] = reader.riichi
    events[0, -1, 5] = 1
    keys = ef.neighbors(events, reader)[0]
    assert keys.tolist() == [
        [2, 3, 5, 6],
        [2, 3, 5, 6],
        [6, 7, 136, 136],
        [136, 136, 10, 11],
        [136] * 4,
        [136] * 4,
        [36, 37, 39, 40],
    ]
    layer = ef.RiverRisk(4)
    with torch.no_grad():
        layer.weight.copy_(torch.eye(4))
    encoded = torch.arange(28.0).reshape(1, 7, 4).requires_grad_()
    pred = layer(encoded, events, reader)
    assert pred[0, 0, 3] == 3
    pred[0, 0, 3].backward()
    assert encoded.grad[0, :, 1].tolist() == [0.5, 0.5, 0, 0, 0, 0, 0]
    safe = torch.zeros((1, 4, 34), dtype=torch.bool)
    safe[0, 1, 2] = True
    fields = ef.river_fields(
        events, reader, torch.zeros((1, 4, 35)), torch.ones((1, 3, 139)), safe
    )
    assert fields[0, 0, 8:].tolist() == [0.25] * 4
    assert fields[0, -1, 4] and fields[0, -1, 8] == 0 and fields[0, -1, 9] > 0.25
    assert not fields[0, 4:6].any()


def test_swap_respects_known_facts_and_similar_odds():
    p = torch.full((1, 4, 34), 0.2)
    p[0, 2, :9] = torch.tensor([0.2, 0.15, 0.1, 0.14, 0.3, 0.01, 0.2, 0.3, 0.25])
    p[0, 2, 27] = 0.15
    safe = torch.zeros_like(p, dtype=torch.bool)
    safe[0, 2, 3] = True
    seen = torch.zeros((1, 34))
    seen[0, 7] = 1
    swap = torch.tensor([False, False, True, False]).view(1, 4, 1)
    expected = p.clone()
    expected[0, 2, :2] = p[0, 2, :2].flip(0)
    assert torch.equal(ef.shuffle_waits(p, safe, seen, swap), expected)


def test_small_tenpai_changes_and_unchanged_predictor_targets():
    ready = torch.tensor([[0.35, 0.5, 0.7], [0.98, 0.02, 0.45]])[..., None]
    state = torch.zeros((2, 89))
    state[0, 6] = 1
    scale = torch.tensor([[1.0, 2.0, 0.5, 0.0], [1.0, 0.5, 2.0, 0.5]])[..., None]
    actual = ef.actor_ready(ready.logit(), state, scale)
    expected = ready.clone()
    expected[0, 0] = 0.4
    expected[1, 2] = 0.4
    torch.testing.assert_close(actual, expected)
    head = hf.PlayerForecast(8)
    memory = torch.randn(2, 4, 8)
    with torch.no_grad():
        head.project.weight.fill_(0.0)
        head.project.weight[:, 35] = 1
    seat, raw = head(
        memory,
        ready.logit(),
        torch.zeros(2, 34),
        torch.full((2,), 70),
        actor_ready=actual,
        seat_latent=False,
    )
    torch.testing.assert_close(seat[:, 1:, :1], actual)
    torch.testing.assert_close(raw.times[..., 0:1], ready)
    torch.testing.assert_close(raw.times.sum(-1), torch.ones(2, 3))


def test_rollout_perturbation_reproduced_after_ppo_shuffle_and_padding():
    n = 34 * 12 * 18
    idx = torch.arange(n)
    events = torch.zeros(n, 1, 12, dtype=torch.long)
    events[:, 0, 1] = 1 + idx % 34
    state = torch.zeros(n, 89)
    state[:, 16] = (idx // 34 % 12) / 12
    state[:, 19] = (idx // (34 * 12)) * 4 / 70
    policy = SimpleNamespace(
        event_seed=torch.zeros((), dtype=torch.long),
        opponents=SimpleNamespace(meld_yaku=True, river_risk=True),
    )
    ef.configure(policy, (0.01, 0.05, 0.02, 1222))
    clean = ef.scales(policy, state, events)
    order = torch.randperm(n)
    wider = torch.nn.functional.pad(events[order], (0, 0, 0, 3))
    repeat = ef.scales(policy, state[order], wider)
    for x, y in zip(clean, repeat, strict=True):
        assert torch.equal(x[order], y)
    river, yaku, swap, calls = clean
    count = (river != 1).int() + (yaku != 1).int() + swap.int() + (calls != 1).int()
    assert count[:, 0].sum() == 0 and count.sum(1).max() == 1
    assert 0.06 < count.sum() / n < 0.10
    assert 0.005 < ((river == 0) | (yaku == 0)).sum() / n < 0.015
    ef.configure(policy, None)
    assert ef.scales(policy, state, events) == (None,) * 4


def sets(*faces, seat=0):
    events = torch.zeros((1, 3 * len(faces) + 1, 12), dtype=torch.long)
    for j, face in enumerate(faces):
        group = events[0, j * 3 : j * 3 + 3]
        chi = isinstance(face, tuple)
        group[:, 0] = KINDS.index("chi" if chi else "pon")
        group[:, 1] = torch.tensor(face) + 1
        group[:, 5] = seat
        group[:, GROUP] = seat * 4 + j + 1
        group[:, OFFSET] = torch.arange(1, 4) if chi else 3
    events[0, -1, GROUP] = seat * 4 + 1  # claimed discard
    return events


def run_meld(events, seen=None):
    state = torch.zeros(1, 89)
    state[0, 8] = 1
    return ef.MeldYaku(8)(
        torch.randn(*events.shape[:2], 8),
        torch.randn(1, 4, 8),
        events,
        state,
        hf.possible_yaku(events, include_self=True),
        torch.zeros(1, 34) if seen is None else seen,
        reader=TileReader(32, KINDS),
    )


@pytest.mark.parametrize(
    "missing,small,big", [(0, True, True), (2, True, False), (3, False, False)]
)
def test_three_wind_calls_and_public_remaining_counts(missing, small, big):
    events = sets(27, 28, 29, seat=1)
    seen = torch.zeros(1, 34)
    seen[0, 27:30] = 0.75
    seen[0, 30] = missing / 4
    pred = run_meld(events, seen)
    inputs = pred.inputs()
    assert (inputs.seats[0, 1, 2:4] > 0).tolist() == [small, big]
    assert not inputs.seats[0, 1, :2].any()
    fields = inputs.fields(events)
    assert not fields[0, -1].any()
    torch.testing.assert_close(fields[0, :9, 7:9], inputs.seats[0, 1, 2:4].expand(9, 2))
    assert not fields[0, :9, 5:7].any()


@pytest.mark.parametrize(
    "name,bit", [(name, i + 5) for i, name in enumerate(ef.HONORS)]
)
def test_winning_honor_labels_and_unknown_rows(name, bit):
    win = {"yaku": [(YAKUS.index(name), 13)]}
    code = ef.settled(win, hf.goals(win))
    assert code == 1 << bit
    pred = run_meld(sets(31, 32, 33))
    ordinary, family, pattern = pred.targets(
        torch.tensor([[code, -1, -1, -1]], dtype=torch.int16)
    )
    assert family[0, 0, (bit - 5) // 2] == 1 + (bit - 5) % 2
    assert (family[0, 1:] == -1).all() and (ordinary[0, 1:] == -1).all()
    assert pattern.tolist() == [[0, -1, -1, -1]]
    assert pred.inputs().seats[0, 0, 1] == 1
    hidden = pred.inputs(torch.zeros(1, 4, 1))
    assert hidden.seats.sum() == 1 and hidden.seats[0, 0, 1] == 1
    assert hidden.members.sum() == 3  # the three already exposed dragon sets


def test_pending_wind_discard_can_still_be_claimed():
    events = sets(27, 28, 29, seat=1)
    seen = torch.zeros(1, 34)
    seen[0, 30] = 0.5
    events[0, -1, 0] = KINDS.index("discard")
    events[0, -1, 1] = 31
    events[0, -1, 6] = 1
    assert run_meld(events, seen).inputs().seats[0, 1, 3] > 0
    events[0, -1, 6] = 2
    assert run_meld(events, seen).inputs().seats[0, 1, 3] == 0


@pytest.mark.parametrize(
    "name,groups,klass",
    [
        ("sanshoku doujun", [(1, 2, 3), (10, 11, 12), (19, 20, 21)], 2),
        ("sanshoku doukou", [2, 11, 20], 10),
        ("ittsu", [(9, 10, 11), (12, 13, 14), (15, 16, 17)], 18),
    ],
)
def test_only_related_groups_get_scored_pattern(name, groups, klass):
    pred = run_meld(sets(*groups, 31))
    win = {
        "seat": 0,
        "yaku": [(YAKUS.index(name), 2)],
        "concealed": [108],
        "tiles": [109],
    }
    chi = isinstance(groups[0], tuple)
    player = SimpleNamespace(
        chis=[[4 * i for i in group] for group in groups] if chi else [],
        pons=[[4 * i, 4 * i + 1, 4 * i + 2] for i in groups] if not chi else [],
        ankans=[],
        daiminkans=[],
        chakans=[],
    )
    code = ef.settled(win, hf.goals(win), SimpleNamespace(players=[player]))
    assert code >> 9 == klass
    assert ef.settled(win, hf.goals(win)) >> 9 == 31
    family = ef.PATTERNS.index(name.replace(" ", "_"))
    member = pred.inputs().members[0, 0, :, -3 + family]
    assert (member[:3] > 0).all() and member[-1] == 0
    assert not pred.inputs().members[0, 0, -1, 0]  # honor cannot be tanyao


def test_repeated_run_does_not_count_as_a_second_suit():
    pred = run_meld(sets((1, 2, 3), (1, 2, 3), 31))
    assert pred.inputs().seats[0, 0, 4] == 0


def test_new_and_legacy_actor_recipe():
    args = cli("--critic-mode", "vrpo")
    config = options.evidence_settings(args, "vrpo")
    assert config == {**options.VRPO_EVIDENCE, **options.EVENT_RATES}
    old = options.evidence_settings(args, "vrpo", {"critic_mode": "vrpo"})
    assert old == {**options.LEGACY_EVIDENCE, **dict.fromkeys(options.EVENT_RATES, 0.0)}
    with pytest.raises(ValueError, match="probabilities"):
        options.evidence_settings(cli("--event-mask", "1"), "vrpo")


@pytest.mark.parametrize("profiles", [False, True])
def test_real_call_hidden_hand_separation_and_auxiliary_gradients(profiles):
    args = build(
        options.settings(
            cli(
                "--critic-mode",
                "vrpo",
                "--flush-profiles" if profiles else "--no-flush-profiles",
                "--actor-width",
                "192",
                "--critic-layers",
                "4",
                "--critic-draw-gate-layer",
                "1",
            ),
            2,
        )
    )
    model = policy_from_config(ppo.training_config(args)).eval()
    assert not model.actor_seat_latent
    pair = [chi_table(last=28), chi_table(last=30)]
    for table in pair:
        table.play(1)
    inputs = model._inputs([table.observation for table in pair])
    z, _, opponents, public, forecast = model(
        inputs,
        actor_only=True,
        predictions=True,
        public_predictions=True,
        forecast_predictions=True,
    )
    torch.testing.assert_close(public[0], public[1])
    members = forecast.players.meld.inputs().members
    torch.testing.assert_close(members[0], members[1])
    assert members[0, 0, 0].any()
    z[0, 0].backward(retain_graph=True)
    assert all(p.grad is None for p in model.opponents.meld_yaku.parameters())
    assert model.opponents.river_risk.weight.grad is None
    assert model.actor_later_calls
    assert model.actor_decision.weight.grad[:, -3:].abs().sum() > 0
    assert model.opponents.wait_head.later.weight.grad is None
    linked = torch.full((2, 1204), -1, dtype=torch.int16)
    linked[:, 1199] = 1
    linked[:, 1200] = 0
    if profiles:
        linked[0, 1201] = 1 << 5  # small dragons
        linked[1, 1201] = 1 << 8  # big winds
    linked[:, 960:966] = 0
    linked[:, 1102] = 1
    linked[:, 1196:1199] = 0
    losses = hf.losses(forecast, [0, 0], (), linked=linked)
    loss = sum(v for k, v in losses.items() if k.endswith("yaku"))
    assert loss.isfinite()
    loss.backward(retain_graph=profiles)
    if profiles:
        # Only settled family members supervise size, and never the other family.
        grad = torch.autograd.grad(
            losses["forecast_honor_type_yaku"],
            forecast.players.meld.honors,
            retain_graph=True,
        )[0]
        assert grad.nonzero().tolist() == [[0, 1, 0, 1], [1, 1, 1, 1]]
        assert grad[0, 1, 0, 1] > 0 and grad[1, 1, 1, 1] < 0
        # This terminal chi precludes both tanyao and toitoi.
        assert model.opponents.meld_yaku.member.weight.grad.norm() == 0
        assert model.opponents.meld_yaku.flush.weight.grad.norm() > 0
    else:
        assert model.opponents.meld_yaku.member.weight.grad.norm() > 0
    assert model.opponents.meld_yaku.family.weight.grad.norm() > 0
    ef.configure(model, (0.0, 1.0, 0.0, 123))
    altered, _, pred, public_changed = model(
        inputs, actor_only=True, predictions=True, public_predictions=True
    )
    torch.testing.assert_close(pred, opponents)
    torch.testing.assert_close(public_changed, public)
    assert not torch.equal(altered, z)
    assert "event_seed" not in model.state_dict()


def test_plausible_call_shift_preserves_support_and_other_seats():
    reader = TileReader(32, KINDS)
    head = DiscardCalls(8)
    state = torch.zeros(1, 89)
    state[:, 19] = 1
    state[:, 6] = 1  # a declared rival
    state[:, 54:88] = 1  # no neighbours left
    state[:, 54 + 4] = 0.25
    ids = torch.zeros(1, 14, dtype=torch.long)
    ids[0, :2] = torch.tensor([5, 28])
    logits, _ = head(
        torch.randn(1, 3, 14, 18), state, ids, torch.zeros(1), reader=reader
    )
    raw = probabilities(logits).detach()
    assert raw[0, 0, 0] == 0 and not raw[..., 3:6].any() and not raw[:, 1:].any()
    factor = torch.tensor([1.0, 2.0, 1.0, 1.0]).view(1, 4, 1)
    altered = ef.actor_calls(raw, factor)
    assert torch.equal(raw == 0, altered == 0)
    assert torch.equal(raw[..., 3:], altered[..., 3:])
    assert altered[0, 0, 1] > raw[0, 0, 1] and (altered.sum(-1) <= 1).all()
    assert (altered.sum(-1) - raw.sum(-1)).max() <= 0.050001
    torch.testing.assert_close(
        raw[0, 0, 1] / raw[0, 0, 2], altered[0, 0, 1] / altered[0, 0, 2]
    )
    assert torch.equal(raw, ef.actor_calls(raw, torch.ones_like(factor)))
    state[:, 54 + 3] = state[:, 54 + 5] = 0.75
    logits, _ = head(
        torch.randn(1, 3, 14, 18), state, ids, torch.zeros(1), reader=reader
    )
    assert probabilities(logits)[0, 0, 0] > 0


def test_later_calls_are_per_seat_conditional_and_use_physical_hand_slots():
    from vlm_rl.envs.mahjong import discard_calls

    ids = torch.zeros(1, 14, dtype=torch.long)
    ids[0, :3] = torch.tensor([28, 5, 39])  # East, normal five, red five
    pred = torch.zeros(1, 3, discard_calls.SIZE)
    pred[:, 1, :3] = -torch.inf
    later = torch.zeros(1, 3, 34, requires_grad=True)
    with torch.no_grad():
        later[0, :, 27] = torch.tensor([0.6, 0.7, 0.9]).logit()
    clean = ef.later_call_fields(ids, pred, later)
    torch.testing.assert_close(
        clean[0, 0], torch.tensor([1.0, 0.0, 1.0, 0.6, 0.0, 0.9])
    )
    assert torch.equal(clean[:, 1], clean[:, 2])
    assert not clean[:, 3:].any() and not clean.requires_grad
    scale = torch.tensor([1.0, 2.0, 1.0, 1.0]).view(1, 4, 1)
    shifted = ef.later_call_fields(ids, pred, later, scale)
    torch.testing.assert_close(shifted[0, 0, 3], torch.tensor(0.65))
    assert torch.equal(shifted[..., 4:], clean[..., 4:])


def test_direct_ron_cost_tracks_actor_tenpai_and_preserves_safe_zero():
    raw = torch.zeros(1, 2, 24)
    raw[..., 0] = 0.4
    raw[..., 3] = 0.2
    raw[0, 1, 6] = 0.1
    raw[..., 9] = 0.5
    raw[0, 1, 12] = 0.05
    ready = torch.tensor([0.45, 0, 0]).reshape(1, 3, 1)
    risk, calls = ef.hand_evidence(raw, ready, torch.ones(1, 4, 1))
    torch.testing.assert_close(
        risk[0, 1, ::3], torch.tensor([0.45, 0.225, 0.1125, 0.5, 0.05625])
    )
    assert risk[0, 0, 6] == 0 and risk[0, 0, 12] == 0 and not calls.any()
    assert raw[0, 1, 0] == 0.4


@torch.inference_mode()
def test_tsumogiri_reaches_actor_oracle_and_public_predictor():
    from vlm_rl.envs.mahjong import vrpo, wu_table

    args = build(
        options.settings(cli("--critic-mode", "vrpo", "--no-oracle-forecast"), 2)
    )
    model = policy_from_config(ppo.training_config(args)).eval()
    table = chi_table()
    table.play(1)
    hidden = vrpo.encode_hands(
        torch.as_tensor(wu_table.Lane.from_table(table)._snap)[None]
    )
    state, tokens, *rest = model._inputs([table.observation])
    history = tokens[:, PAD_HAND:]
    discard = history[..., 0] == KINDS.index("discard")
    assert history[..., 7][discard].tolist() == [1]
    # Change only the original discard, leaving the called tile's flag intact.
    tedashi = tokens.clone()
    tedashi[:, PAD_HAND:, 7].masked_fill_(discard, 0)

    def outputs(t):
        actor, _, public, q = model(
            (state, t, *rest, hidden),
            public_predictions=True,
            action_values=True,
            vector_q=True,
        )
        return actor.softmax(-1), public, q

    for a, b in zip(outputs(tokens), outputs(tedashi), strict=True):
        assert a.isfinite().all() and b.isfinite().all()
        assert not torch.equal(a, b)


def test_clean_reports_and_oracle_q_remain_separate_from_actor_augmentation():
    import json

    from experiments.mahjong_wu_explain import explain
    from vlm_rl.envs.mahjong import vrpo, wu_table

    model = policy_from_config(
        ppo.training_config(
            build(
                options.settings(
                    cli("--critic-mode", "vrpo", "--no-oracle-forecast"), 2
                )
            )
        )
    ).eval()
    table = chi_table()
    table.play(1)
    report = explain(model, table, top=2)
    json.dumps(report, allow_nan=False)
    assert report["river_neighbors"][0]["seat"] == 0
    assert len(report["public_yaku_given_win"][1]["sets"][0]["tiles"]) == 3
    assert report["public_yaku_given_win"][1]["sets"][0]["related"]["daisangen"] == 0
    own = report["public_yaku_given_win"][1]
    assert own["p_win"] is None and "p_win_and_related" not in own["sets"][0]
    assert own["flush"]["suit_given_flush"] == {"m": 1.0, "p": 0.0, "s": 0.0}
    related = own["sets"][0]["related"]
    assert related["honitsu"] + related["chinitsu"] == pytest.approx(
        own["flush"]["p_flush"]
    )
    for player in report["public_yaku_given_win"]:
        detail = player["pattern_details"]
        assert list(detail["sanshoku_doujun"]) == [
            "123",
            "234",
            "345",
            "456",
            "567",
            "678",
            "789",
        ]
        assert list(detail["sanshoku_doukou"]) == list("123456789")
        assert list(detail["ittsu"]) == list("mps")
        for name in ef.PATTERNS:
            assert sum(detail[name].values()) == pytest.approx(player["families"][name])
        assert detail["none"] + sum(
            player["families"][k] for k in ef.PATTERNS
        ) == pytest.approx(1)
    other_turn = chi_table()
    other_turn.play(1)
    other_turn.play(0)
    assert other_turn.turn != 1
    rival = explain(model, other_turn, top=1)["public_yaku_given_win"][1]
    group = rival["sets"][0]
    assert 0 < rival["p_win"] < 1
    assert group["related"]["sanshoku_doujun"] > 0
    assert group["p_win_and_related"] == {
        key: rival["p_win"] * p for key, p in group["related"].items()
    }
    for item in report["choices"]:
        for opponent in item["opponents"]:
            assert 0 <= opponent["p_call_if_discarded_later"] <= 1
            assert 0 <= opponent["p_tsumo"] <= 1
        assert sum(o["p_call"] for o in item["opponents"]) <= 1.00001
        assert all(o["p_call_by_kind"]["chi"] == 0 for o in item["opponents"][1:])
    hidden = vrpo.encode_hands(
        torch.as_tensor(wu_table.Lane.from_table(table)._snap)[None]
    )
    base = model._inputs([table.observation])
    inputs = (*base, hidden)
    with torch.no_grad():
        clean, _, q = model(inputs, action_values=True, vector_q=True)
        for seed in range(5):
            ef.configure(model, (0.0, 1.0, 0.0, seed))
            act, _, after = model(inputs, action_values=True, vector_q=True)
            torch.testing.assert_close(q, after)
            torch.testing.assert_close(model(base, actor_only=True)[0], act)
        ef.configure(model, None)
        torch.testing.assert_close(model(base, actor_only=True)[0], clean)


@torch.no_grad()
def test_tenpai_shift_reaches_discard_and_rank_without_changing_stored_quotes(
    monkeypatch,
):
    from vlm_rl.envs.mahjong import calculated_hand as calc

    model = policy_from_config(
        ppo.training_config(build(options.settings(cli("--critic-mode", "vrpo"), 2)))
    ).eval()
    table = chi_table()
    table.play(1)
    inputs = model._inputs([table.observation])
    # Force a moderate prior and a positive ron cost for each unsafe tile.
    model.opponents.ready_wait.weight.zero_()
    model.opponents.ready_wait.bias.zero_()
    seen = {}
    for name, layer in (
        ("discard", model.actor_decoder.forecast.project),
        ("rank", model.actor_rank_risk.hand),
    ):
        layer.register_forward_pre_hook(
            lambda _, args, key=name: seen.setdefault(key, []).append(args[0].clone())
        )
    clean = model(inputs, actor_only=True, return_discard_risks=True)
    factor = torch.ones(1, 4, 1)
    factor[:, 1] = 2
    monkeypatch.setattr(
        ef, "scales", lambda *args: (factor, None, None, torch.ones_like(factor))
    )
    shifted = model(inputs, actor_only=True, return_discard_risks=True)
    assert torch.equal(clean[-1], shifted[-1])
    before, after = [x[..., calc.EXPOSURE] for x in seen["discard"]]
    assert before[..., 0].any()
    torch.testing.assert_close(after[..., 0], 1.1 * before[..., 0])
    assert torch.equal(before[..., 1:], after[..., 1:])
    before, after = seen["rank"]
    assert before[..., 2:4].any()
    torch.testing.assert_close(after[..., 2:4], 1.1 * before[..., 2:4])
    assert torch.equal(before[..., 4:], after[..., 4:])


def test_predictor_metrics_count_actual_discards_only():
    from experiments.mahjong_wu_diagnostics import Predictions
    from vlm_rl.envs.mahjong import discard_calls, opponents

    n = 3
    state = torch.zeros(n, 89)
    tokens = torch.zeros(n, 15, 12, dtype=torch.long)
    choices = torch.zeros(n, 1, 4, dtype=torch.long)
    choices[:, :, 0] = 1
    choices[:, :, 2] = 1
    linked = torch.full((n, 1204), -1, dtype=torch.int16)
    truth = linked[:, :820].view(n, 4, 205)
    for i in range(n):
        _, selected = discard_calls.begin(truth[i], 0, 0)
        selected[0, i] = 1
    z = torch.zeros(n, 3, 139)
    counts = torch.zeros(n, 4, 34, 5)
    tokens[:, 14, 0] = KINDS.index("discard")
    tokens[:, 14, 1] = 5
    tokens[:, 14, 5] = 1
    truth[:, 0, 0] = 1
    truth[:, 0, 1:35] = 0
    truth[:, 0, opponents.SAFE] = 0
    linked[:, 1199] = 1
    linked[:, 966:1102] = 0
    linked[:, 966] = 1
    linked[:, 966 + 34] = 1
    linked[:, 1103:1106] = torch.tensor([1, 0, 1])
    forecast = SimpleNamespace(
        active=torch.tensor([[True], [False], [True]]),
        players=SimpleNamespace(
            tsumo_logits=torch.zeros(n, 3, 3),
            later_calls=torch.zeros(n, 3, 34),
            yaku_logits=None,
            meld=None,
            scores=None,
        ),
    )
    meters = Predictions()
    meters.add(
        (z, torch.zeros(n, 4, 35), counts),
        linked,
        forecast,
        (state, tokens, choices),
        torch.zeros(n, dtype=torch.long),
        river_reader=TileReader(32, KINDS),
    )
    report = meters.report()
    assert report["called"]["positive"] == 3 and report["called"]["n"] == 3
    for kind in discard_calls.CALLS:
        row = report["called_" + kind]
        assert row["positive"] == 1 and row["n"] == 3
    assert report["river_near_1"]["n"] == report["river_near_2"]["n"] == 6
    assert report["later_calls"]["n"] == 6 and report["later_calls"]["positive"] == 2
    assert report["tsumo_rank_drop"]["positive"] == n
