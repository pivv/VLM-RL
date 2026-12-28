"""Public passage evidence, immediate ron safety, and matched arena decisions."""

from dataclasses import replace

import pytest
import torch

from experiments import mahjong_arena_discards as audit
from experiments import mahjong_ppo as ppo
from experiments import mahjong_wu_args as options
from experiments.mahjong_mixed import policy_from_config
from experiments.mahjong_wu_explain import explain
from vlm_rl.envs.mahjong import safety
from vlm_rl.envs.mahjong.constants import PAD_HAND
from vlm_rl.envs.mahjong.env import Choice, PublicMove
from vlm_rl.envs.mahjong.opponent_tiles import TileReader
from vlm_rl.envs.mahjong.policy import KINDS, encode
from vlm_rl.envs.mahjong.response_decoder import expand_events

from .test_grouped_responses import chi_table
from .test_riichi_kan import READY, deal
from .test_wu_scale import build, cli


def view(moves, seat=0):
    obs = deal(READY, [33]).observation
    seats = tuple(
        replace(
            p,
            discards=tuple(
                m.tiles[0]
                for m in moves
                if m.seat == i and m.kind in ("discard", "riichi")
            ),
        )
        for i, p in enumerate(obs.seats)
    )
    return replace(obs, seat=seat, history=moves, seats=seats)


@pytest.mark.parametrize("observer", range(4))
def test_public_history_agrees_with_arena_in_all_seats(observer):
    moves = (
        PublicMove(1, "discard", (16,)),
        PublicMove(2, "chi", (8, 12, 16), called=2, source=1),
        PublicMove(2, "discard", (80,)),
        PublicMove(3, "riichi", (17,), drawn=True),
        PublicMove(0, "discard", (48,), drawn=True),
        PublicMove(1, "discard", (32,)),
        PublicMove(2, "discard", (84,), drawn=True),
        PublicMove(3, "discard", (60,), drawn=True),
        PublicMove(0, "discard", (52,), drawn=True),
        PublicMove(1, "discard", (56,), drawn=True),
        PublicMove(3, "discard", (76,), drawn=True),
        PublicMove(0, "pon", (76, 77, 78), called=0, source=3),
        PublicMove(0, "discard", (88,)),
        PublicMove(1, "daiminkan", (89, 90, 91, 88), called=3, source=0),
    )
    reader = TileReader(32, KINDS)
    for length in range(len(moves) + 1):
        obs = view(moves[:length], observer)
        events = torch.tensor(
            expand_events(encode(obs).tokens, obs.history)[PAD_HAND:]
        )[None]
        events = torch.nn.functional.pad(events, (0, 0, 0, 5))
        facts = safety.passage_fields(events, reader)
        assert facts.shape == (1, 4, 34, 8)
        ids = torch.arange(35)[None]
        args = events, ids, ids, reader.indices, reader.discard, reader.riichi
        expected = safety.durable_reads(*args, current=True)
        torch.testing.assert_close(
            expected, safety.durable_reads(*args, current=True, passage=facts)
        )
        absolute = facts[0].roll(observer, 0)
        known = safety.face_safety(obs)
        for seat in range(4):
            tags = audit.evidence(obs, seat, known[seat])
            for col, reason in enumerate(
                ("river", "after_riichi", "same_cycle", "tsumogiri", "repeated")
            ):
                assert absolute[seat, :, col].nonzero().flatten().tolist() == sorted(
                    f for f, tag in tags.items() if tag == reason
                )
        if length == 5:
            assert absolute[0, 20, 3] and not absolute[0, 20, :3].any()
            assert absolute[3, 12, 1]
        if length == 9:
            assert absolute[0, 20, 4] and absolute[0, 8, 3]
    assert absolute[..., 5:].nonzero().tolist() == [[0, 19, 1], [1, 22, 2], [2, 4, 0]]
    assert not absolute[0, :, 3:5].any()


def test_discard_stats_collapse_red_and_require_common_safety():
    moves = (
        PublicMove(1, "riichi", (4,)),
        PublicMove(2, "riichi", (32,)),
        PublicMove(3, "discard", (44,)),
    )
    obs = replace(
        view(moves),
        choices=tuple(Choice("discard", (tile,)) for tile in (16, 17, 4, 44)),
    )
    stats = audit.new_stats()
    audit.record(stats, obs, 4, {1, 2}, [2])
    audit.record(stats, obs, 11, {1, 2}, [3])
    assert stats["riichi"]["confirmed"] == stats["riichi"]["after_riichi"] == 1
    assert stats["riichi"]["bypass"] == stats["riichi"]["bypass.riichi_hit"] == 1
    assert stats["riichi"]["confirmed.other_hit"] == 1
    assert audit.suji_order(obs, 1, [4, 6, 27]) == {4: 2, 6: 3, 27: 1}
    assert stats["bypass"]["no_suji"]["hits"] == 1
    assert stats["bypass_faces"]["5m"]["uniform_sum"] == 0.5
    assert stats["bypass_faces"]["2m"]["uniform_sum"] == 0.5
    audit.record(stats, replace(obs, choices=obs.choices[:-1]), 1, {1, 2}, [3])
    assert stats["riichi"]["no_safe"] == 1
    assert stats["no_safe_faces"]["2m"]["hits"] == 0
    assert stats["riichi"]["unconfirmed"] == 2
    assert stats["riichi"]["unconfirmed.riichi_hit"] == 1
    assert stats["riichi"]["unconfirmed.other_hit"] == 1


def test_first_riichi_response_tracks_kept_copies_and_new_public_evidence():
    prior = replace(view(()), hand=(16, 17, 24, 28, 32))
    obs = replace(
        view((PublicMove(1, "riichi", (18,)), PublicMove(2, "discard", (25,)))),
        hand=(16, 17, 24, 28, 36),
        choices=tuple(Choice("discard", (t,)) for t in (16, 17, 24, 28, 36)),
    )
    stats = audit.new_stats()
    audit.record(stats, obs, 4, {1}, [], before=(prior, 32))
    c = stats["first_defense"]
    assert c["held_unknown"] == 3 and c["became_safe"] == 2
    assert c["became_river"] == c["became_after_riichi"] == c["only_new"] == 1
    # Drawing another copy after throwing the last copy does not count as keeping it.
    prior = replace(prior, hand=(19, 28))
    audit.record(stats, obs, 4, {1}, [], before=(prior, 19))
    assert c["held_unknown"] == 4 and c["became_safe"] == 2
    assert c["only_new"] == 1


def test_first_riichi_response_separates_spent_genbutsu_from_unknown():
    old = (PublicMove(1, "discard", (16,)),)
    prior = replace(view(old), hand=(17, 28))
    obs = replace(
        view(old + (PublicMove(1, "riichi", (24,)),)),
        hand=(28, 36),
        choices=(Choice("discard", (28,)), Choice("discard", (36,))),
    )
    stats = audit.new_stats()
    audit.record(stats, obs, 7, {1}, [1, 2], before=(prior, 17))
    c = stats["first_defense"]
    assert c["n"] == c["no_safe"] == c["spent_last_river"] == 1
    assert stats["riichi"]["unconfirmed.riichi_hit"] == 1
    assert stats["riichi"]["unconfirmed.other_hit"] == 0


def test_model_is_opt_in_and_public_before_face_merge():
    flags = [
        "--critic-mode",
        "vrpo",
        "--actor-width",
        "192",
        "--critic-layers",
        "4",
        "--critic-draw-gate-layer",
        "1",
    ]
    legacy = options.settings(cli(*flags), 8)
    legacy.pop("reader_passage")
    assert not options.settings(cli(), 8, legacy)["reader_passage"]
    with pytest.raises(ValueError, match="new run"):
        options.settings(cli("--reader-passage"), 8, legacy)
    new = options.settings(cli(*flags, "--reader-passage"), 8)
    assert options.settings(cli(), 8, new)["reader_passage"]
    cfg = ppo.training_config(build(new))
    model = policy_from_config(cfg).eval()
    old = policy_from_config(
        {k: v for k, v in cfg.items() if k != "reader_passage"}
    ).eval()
    missing, extra = model.load_state_dict(old.state_dict(), strict=False)
    assert (
        set(missing) == {"actor_passage.weight", "opponents.tiles.passage.weight"}
        and not extra
    )
    pair = [chi_table(last=28), chi_table(last=30)]
    for t in pair:
        t.play(1)
    inputs = model._inputs([t.observation for t in pair])
    flags = {"actor_only": True, "predictions": True, "public_predictions": True}
    with torch.no_grad():
        torch.testing.assert_close(old(inputs, **flags), model(inputs, **flags))
        model.opponents.tiles.passage.weight.normal_()
        model.actor_passage.weight.normal_()
    actor, _, opponents, public = model(inputs, **flags)
    torch.testing.assert_close(public[0], public[1])
    actor[0, 0].backward(retain_graph=True)
    assert model.opponents.tiles.passage.weight.grad is None
    assert model.actor_passage.weight.grad[:-24].norm() > 0
    assert model.actor_passage.weight.grad[-24:].norm() > 0
    opponents[0, :, 0].sum().backward()
    assert model.opponents.tiles.passage.weight.grad.norm() > 0
    report = explain(model, pair[0], top=14)
    assert report["reader_passage"]
    for choice in report["choices"]:
        for p in choice.get("opponents", []):
            assert p["safe_now"] == (p["safety_reason"] is not None)
            if p["safe_now"]:
                assert p["p_ron_legal"] == 0


@pytest.mark.parametrize("fast", [False, True])
def test_last_reader_sees_only_other_discards_and_not_private_keys(monkeypatch, fast):
    from vlm_rl.envs.mahjong import wu_fast

    with pytest.raises(ValueError, match="two joint"):
        options.settings(cli("--reader-all-rivers", "--reader-layers", "1"), 2)
    config = options.settings(
        cli("--critic-mode", "vrpo", "--reader-passage", "--reader-all-rivers"), 2
    )
    assert options.settings(cli(), 2, config)["reader_all_rivers"]
    model = policy_from_config(ppo.training_config(build(config))).eval()
    reader = model.opponents.tiles
    assert reader.all_rivers
    monkeypatch.setattr(wu_fast, "fused", lambda _: fast)
    q = torch.randn(1, 4, 35, 32)
    hand = torch.randn(1, 14, 128)
    public = torch.randn(1, 9, 32)
    padding = torch.zeros(1, 9, dtype=torch.bool)
    padding[:, -1] = True
    ev = torch.zeros(1, 4, 12, dtype=torch.long)
    ev[..., 0] = torch.tensor(
        [reader.discard, reader.riichi, reader.chi, reader.discard]
    )
    ev[..., 5] = 2
    ev[..., 6] = 1

    def read(p=public, h=hand, query=q):
        return reader.joint_faces(
            query, p, padding, ev, h, torch.zeros(1, 14, dtype=torch.bool)
        )

    own, first, last = read()
    torch.testing.assert_close(read(h=hand + 1)[0], own, atol=0, rtol=0)
    qq = q.clone()
    qq[:, 2] = torch.randn_like(qq[:, 2])
    different = read(query=qq)
    torch.testing.assert_close(own, different[0])
    torch.testing.assert_close(last[:, [0, 2]], different[2][:, [0, 2]])
    for index in range(4):
        hist = public.clone()
        hist[:, index + 5] = torch.randn_like(hist[:, index + 5])
        a, b, c = read(p=hist)
        torch.testing.assert_close(b[:, [0, 2]], first[:, [0, 2]], atol=0, rtol=0)
        if index < 2:
            assert not torch.allclose(a, own)
            assert not torch.allclose(c[:, 0], last[:, 0])
        elif index == 3:
            torch.testing.assert_close((a, b, c), (own, first, last))
    # Holding encoded public keys fixed, a meld cannot be shared. Earlier
    # public layers can legitimately contextualize a discard with a meld.
    ev[..., 0] = reader.chi
    only_melds = public.clone()
    only_melds[:, 5:] = torch.randn_like(public[:, 5:])
    torch.testing.assert_close(read(p=only_melds)[0], read()[0])


def test_legal_risk_scored_within_target_not_pooled_across_opponents():
    from collections import Counter

    from experiments.mahjong_wu_defense import record_target

    counter = Counter()
    truth = {1: True, 2: False, 3: False}
    dist = {1: 1, 2: 2, 3: 1}
    suji = {1: 1, 2: 1, 3: 2}
    record_target(counter, {1: 0.05, 2: 0.2, 3: 0.1}, truth, 1, dist, True, suji)
    record_target(counter, {1: 0.1, 2: 0.2, 3: 0.03}, truth, 1, dist, True, suji)
    record_target(counter, {1: 0.1, 2: 0.1, 3: 0.3}, truth, 1, dist, True, suji)
    record_target(counter, {2: 0.1, 3: 0.2}, truth, 1, dist, False, {2: 1, 3: 2})
    assert (
        counter["safer_scored_higher"]
        == counter["same_lower_available"]
        == counter["tied"]
        == 1
    )
    assert counter["ron"] == counter["picked"] == 3
    assert counter["faces"] == 11 and counter["pairs"] == 6
    assert counter["ordered"] == 1.5
    assert counter["decisions"] == 4
    assert counter["uniform_sum"] == 1
    assert counter["minimum_sum"] == counter["suji_sum"] == 1.5


@pytest.mark.parametrize("fast", [False, True])
def test_counts_only_separates_public_self_and_rival_counts(fast, monkeypatch):
    from vlm_rl.envs.mahjong import wu_fast

    config = options.settings(cli("--critic-mode", "vrpo", "--ftt-model"), 2)
    model = policy_from_config(ppo.training_config(build(config))).eval()
    reader = model.opponents.tiles
    assert reader.face_key is not None and model.opponents.correction is None
    table = chi_table(last=28)
    table.play(1)
    inputs = model._inputs([table.observation])
    state, tokens = inputs[:2]
    monkeypatch.setattr(wu_fast, "fused", lambda _: fast)

    def predict(s, t):
        return model(
            (s, t, *inputs[2:]),
            actor_only=True,
            predictions=True,
            public_predictions=True,
            count_predictions=True,
        )[2:]

    # Alter private ordering and drawn flags only. Risk keys track tile type.
    slots = torch.arange(PAD_HAND)
    slots[0], slots[1] = 1, 0
    changed = tokens.clone()
    changed[:, :PAD_HAND] = tokens[:, slots]
    changed[:, :2, 7] = 1
    # Keep aligned candidate safety for the reordered slots.
    inputs[8][:, :2] = 0
    original, public, counts = predict(state, tokens)
    permuted, shown, held = predict(state, changed)
    torch.testing.assert_close(permuted[..., :35], original[..., :35])
    torch.testing.assert_close(permuted[..., 35:49], original[..., 35:49][..., slots])
    torch.testing.assert_close((shown, held), (public, counts))
    original[..., 35].sum().backward()
    assert reader.face_key.weight.grad.abs().sum() > 0

    # A different private copy count changes only the rival projection.
    extra = state.clone()
    extra[:, 54] += 0.25
    _, reported, revised = predict(extra, tokens)
    torch.testing.assert_close(public[:, 0], reported[:, 0])
    torch.testing.assert_close(counts[:, 0], revised[:, 0])
    assert not torch.allclose(counts[:, 1:], revised[:, 1:])
    # There is no additional direct path via the private histogram.
    extra = state.clone()
    extra[:, 20:54] = 0
    torch.testing.assert_close(predict(extra, tokens)[0][..., :49], original[..., :49])


def test_optional_hand_ron_is_a_zero_initialized_residual():
    with pytest.raises(ValueError, match="without --hand-ron"):
        options.settings(
            cli(
                "--critic-mode",
                "vrpo",
                "--ftt-model",
                "--hand-ron",
                "--reader-counts-only",
            ),
            2,
        )
    cfg = options.settings(cli("--critic-mode", "vrpo", "--ftt-model", "--hand-ron"), 2)
    assert not cfg["reader_counts_only"]
    model = policy_from_config(ppo.training_config(build(cfg))).eval()
    table = chi_table(last=28)
    table.play(1)
    inputs = model._inputs([table.observation])
    head = model.opponents.tiles.hand_ron
    assert head[-1].weight.count_nonzero() == 0
    out = model(inputs, actor_only=True, predictions=True)[2]
    out[..., 35].sum().backward()
    assert head[-1].weight.grad.abs().sum() > 0
    model.opponents.tiles.hand_ron = None
    torch.testing.assert_close(model(inputs, actor_only=True, predictions=True)[2], out)


@pytest.mark.parametrize("observer", range(4))
def test_public_discard_sources_and_completed_passes(observer):
    moves = (
        PublicMove(3, "discard", (16,)),
        PublicMove(0, "chi", (8, 12, 16), called=2, source=3),
        PublicMove(0, "discard", (108,)),
        PublicMove(1, "riichi", (32,)),
        PublicMove(2, "discard", (44,)),
        PublicMove(3, "discard", (60,)),
    )
    obs = view(moves, observer)
    events = torch.tensor(expand_events(encode(obs).tokens, obs.history)[PAD_HAND:])[
        None
    ]
    reader = TileReader(32, KINDS)
    reader.discard_sources = True
    for pending in (True, False):
        facts = safety.passage_fields(events, reader, pending=torch.tensor([pending]))[
            0
        ].roll(observer, 0)
        assert facts.shape == (4, 34, 12)
        assert facts[0, 4, 8:].tolist() == [1, 0, 0, 0]  # claimed
        assert facts[1, 27, 8:].tolist() == [1, 0, 1, 0]  # honor
        assert facts[0, 27, 8:].tolist() == [0, 0, 0, 0]  # own discard
        assert facts[1, 11, 8:].tolist() == [0, 1, 0, 0]  # after declaration
        assert facts[0, 11, 8:].tolist() == [0, 1, 0, 1]
        assert facts[0, 15, 8:].tolist() == [1, 0, not pending, 0]
