"""WL can see only evidence available when a discard was made."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from experiments import mahjong_ppo, mahjong_recipe
from experiments.mahjong_mixed import policy_from_config
from experiments.mahjong_observer_data import wk_config
from experiments.mahjong_observer_fit import VARIANTS
from vlm_rl.envs.mahjong import safety, wait_profiles
from vlm_rl.envs.mahjong.constants import PAD_HAND
from vlm_rl.envs.mahjong.env import PublicMove
from vlm_rl.envs.mahjong.policy import KINDS, encode
from vlm_rl.envs.mahjong.response_decoder import expand_events

from .test_riichi_kan import READY, deal


def fields(events, dealer):
    return safety.discard_context(
        events, dealer, KINDS.index("discard"), KINDS.index("riichi")
    )


def test_batched_rivers_match_independent_histories_with_repeated_faces():
    rng = torch.Generator().manual_seed(365)
    discard, riichi = KINDS.index("discard"), KINDS.index("riichi")
    events = torch.zeros(5, 96, 9, dtype=torch.long)
    dealers = torch.eye(4)[torch.arange(len(events)) % 4]
    expected = torch.zeros(*events.shape[:2], safety.RIVER_CONTEXT)
    for b, length in enumerate((0, 1, 28, 79, 96)):
        rivers = [set() for _ in range(4)]
        announced = [0] * 4
        moved = [0] * 4
        previous = [0] * 34
        for i, (seat, face, kind, red) in enumerate(
            torch.randint(4, (length, 4), generator=rng).tolist(), 1
        ):
            role = KINDS.index("pon") if kind == 0 else discard
            if kind == 1 and not announced[seat]:
                role = riichi
            row = events[b, i - 1]
            row[0], row[1], row[5], row[6] = role, face + 1 + 34 * (red == 0), seat, i
            if role in (discard, riichi):
                flags = expected[b, i - 1]
                for target in range(4):
                    flags[4 * target + 3] = bool(announced[target])
                    if target == seat:
                        continue
                    if face in rivers[target]:
                        flags[4 * target] = 1
                    elif announced[target] and previous[face] > announced[target]:
                        flags[4 * target + 1] = 1
                    elif previous[face] > moved[target]:
                        flags[4 * target + 2] = 1
                flags[16] = dealers[b, seat]
                if role == riichi:
                    flags[17 + any(announced)] = 1
                    announced[seat] = i
                previous[face] = i
                rivers[seat].add(face)
            moved[seat] = i
    torch.testing.assert_close(fields(events, dealers), expected, rtol=0, atol=0)


@pytest.mark.parametrize("observer", range(4))
def test_before_each_discard_matches_public_rule_engine_in_all_seats(observer):
    # The first 5m is red. A later copy is in the same river class.
    moves = (
        PublicMove(1, "discard", (16,)),
        PublicMove(2, "chi", (8, 12, 16), called=2, source=1),
        PublicMove(2, "discard", (80,)),
        PublicMove(3, "riichi", (17,)),
        PublicMove(0, "discard", (48,)),
        PublicMove(1, "riichi", (49,)),
        PublicMove(2, "discard", (18,)),
        PublicMove(3, "discard", (60,), drawn=True),
        PublicMove(0, "discard", (50,)),
    )
    obs = replace(deal(READY, [33]).observation, history=moves, seat=observer, dealer=2)
    data = encode(obs)
    tokens = torch.tensor(expand_events(data.tokens, moves)[PAD_HAND:])[None]
    dealers = torch.tensor(data.state[8:12])[None]
    result = fields(tokens, dealers)[0]
    assert result.shape == (len(tokens[0]), safety.RIVER_CONTEXT)
    # Check all prefixes including history padding and all three meld pieces.
    assert result[tokens[0, :, 0] == KINDS.index("chi")].eq(0).all()
    assert result[0].eq(0).all()
    for i, move in enumerate(moves):
        if move.kind == "chi":
            continue
        j = int(torch.where(tokens[0, :, 6] == len(moves) - i)[0][0])
        torch.testing.assert_close(
            result[: j + 1], fields(tokens[:, : j + 1], dealers)[0]
        )
        before = moves[:i]
        seats = tuple(
            replace(
                s,
                discards=tuple(
                    m.tiles[0]
                    for m in before
                    if m.seat == k and m.kind in ("discard", "riichi")
                ),
            )
            for k, s in enumerate(obs.seats)
        )
        view = replace(obs, history=before, seats=seats)
        expected = safety.face_safety(view)[:, move.tiles[0] // 4].copy()
        expected[move.seat] = 0
        targets = result[j, :16].view(4, 4)
        actual = targets[:, :3].numpy() @ np.array([1, 2, 3])
        np.testing.assert_array_equal(actual, np.roll(expected, -observer))
        declared = {m.seat for m in before if m.kind == "riichi"}
        assert targets[:, 3].bool().tolist() == [
            (observer + k) % 4 in declared for k in range(4)
        ]
        assert result[j, 16:].bool().tolist() == [
            move.seat == obs.dealer,
            i == 3,
            i == 5,
        ]
    padded = torch.nn.functional.pad(tokens, (0, 0, 0, 4))
    torch.testing.assert_close(fields(padded, dealers)[0, :-4], result)
    assert not fields(padded, dealers)[0, -4:].any()


def test_wl_matches_supervised_variant_and_keeps_public_counts_private():
    command = mahjong_recipe.command(
        "public_players_forecast_critic", "train", experiment="WL"
    )
    cfg = mahjong_ppo.training_config(mahjong_ppo.parse_args(command[4:])[1])
    assert cfg["out"].endswith("-WL")
    assert cfg == wk_config() | VARIANTS["wl"] | {"out": cfg["out"]}
    p = policy_from_config(cfg).eval()
    assert (
        p.hand_observer.face.embedding_dim == 128
        and len(p.hand_observer.encoder.layers) == 2
    )
    assert p.public_encoder.layers[0].self_attn.embed_dim == 96
    # One discard claimed for a pon, counted once. Two more copies plus the
    # dora indicator are public. The fourth copy might be in our hand.
    ob = deal(READY, [23]).observation
    history = (
        PublicMove(2, "discard", (16,)),
        PublicMove(3, "pon", (16, 17, 18), called=0, source=2),
    )
    ob = replace(ob, history=history, dealer=2)
    data = encode(ob)
    tokens = torch.tensor(expand_events(data.tokens, history)[PAD_HAND:])[None]
    _, (_, seen) = p.opponents.tiles.public(tokens)
    assert seen[0, 4] == 0.75 and seen.sum() == 1
    state = torch.tensor(data.state)[None]
    flags = torch.zeros(1, 4, 3)
    all_tokens = torch.nn.functional.pad(tokens, (0, 0, PAD_HAND, 0))
    prev = torch.zeros(1, 4, 16, 12)
    # Verify the feature really enters the public memory and receives gradients.
    out = p._public_memory(state, all_tokens, previous=prev, flags=flags)
    out[0, 1 + 4 + 1, 0].backward()
    assert p.opponents.tiles.context.weight.grad.abs().sum() > 0


def test_exact_suji_overrides_network_for_discard_and_riichi():
    obs = deal(READY, [23]).observation
    policy = policy_from_config(wk_config() | VARIANTS["wl"]).eval()
    encoded = policy.encode(obs)
    inputs = policy._inputs([encoded])
    with torch.no_grad():
        *_, pred = policy(inputs, observer_only=True)
    tested = set()
    for i, choice in enumerate(obs.choices):
        if choice.kind not in ("riichi", "discard") or choice.tiles[0] != obs.hand[-1]:
            continue
        codes = torch.tensor(encoded.wait_codes[4 + i])
        expected = wait_profiles.unpack(codes, torch.float32)
        assert (
            expected[20, wait_profiles.S + wait_profiles.POSITIONS.index("full_suji")]
            == 1
        )
        assert bool(
            expected[20, wait_profiles.S + wait_profiles.POSITIONS.index("riichi_suji")]
        ) == (choice.kind == "riichi")
        torch.testing.assert_close(pred.wait_profile[0, i], expected)
        tested.add(choice.kind)
    assert tested == {"riichi", "discard"}


def test_wait_hit_excludes_safe_faces_and_missing_waits_and_splits_ties():
    from experiments.mahjong_observer_eval import Metrics, best_wait

    metrics = Metrics()
    truth = torch.tensor([[0, 1, 0, 0], [0, 0, 0, 1], [1, 1, 1, 1]])
    scores = torch.tensor(
        [[0.9, 0.6, 0.6, 0.1], [0.9, 0.1, 0.2, 0.4], [0.5, 0.5, 0.5, 0.5]]
    )
    eligible = torch.tensor(
        [[False, True, True, True], [True, True, True, False], [True] * 4]
    )
    best_wait(metrics, "example", truth, scores, eligible)
    report = metrics.report()
    assert report["example.hit"] == {"rows": 1, "mean": 0.5}
    assert report["example.uniform"] == {"rows": 1, "mean": 0.3333}
