"""WH uses synthetic histories for decisions and natural matches for prediction."""

import json
from collections import Counter
from functools import partial

import numpy as np
import pytest
import torch

from experiments import mahjong_ppo as train
from experiments import mahjong_recipe as recipe
from experiments.mahjong_curriculum import (
    WC_ENDS,
    WC_SCHEDULE,
    WH_SCHEDULE,
    deal_near_ready,
    practice_contexts,
    practice_table,
)
from experiments.mahjong_lq import matches_at
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import hand_forecast, opponents
from vlm_rl.envs.mahjong.shape import distance
from vlm_rl.rollout import PolicyStep, Rollout

from .test_t_inputs import policy

BOUNDARIES = [
    [1, 1, 24000, 28000, 24000, 24000],
    [6, 2, 17000, 24000, 31100, 25900],
    [8, 0, 25000, 22500, 24500, 28000],
]


def test_normal_bootstrap_and_graduation():
    assert WH_SCHEDULE[0] == "normal"
    assert set(WH_SCHEDULE[328:]) == {"normal"}
    assert matches_at(1, "WH") == 8 and matches_at(1, "WG") == 0
    for end in WC_ENDS:
        assert Counter(WH_SCHEDULE[:end]) == Counter(WC_SCHEDULE[:end])
    games = [{"boundaries": BOUNDARIES, "ranks": [2, 3, 4, 1]}]
    contexts = practice_contexts(games, 41, 32)
    assert contexts == practice_contexts([{"boundaries": BOUNDARIES}], 41, 32)
    assert set(contexts.values()) == set(map(tuple, BOUNDARIES)) | {
        (0, 0, 25000, 25000, 25000, 25000)
    }
    recent = games * 64
    assert practice_contexts(recent, 41, 32) == practice_contexts(
        [{"boundaries": []}] + recent, 41, 32
    )
    with pytest.raises(ValueError):
        practice_contexts([], 0, 32)


def test_wh_extensions_cannot_reintroduce_drills_or_predictor_labels():
    argv = recipe.command(
        "public_players_forecast_critic", "train", experiment="WH", workers=1
    )[4:]
    extension = [*argv, "--schedule-updates", "388", "--updates", "404"]
    _, args = train.parse_args(extension)
    assert all(
        train.scheduled_start(args, i) == ("normal", None) for i in range(329, 405)
    )
    with pytest.raises(SystemExit):
        train.parse_args([*extension, "--practice-updates", "16"])
    with pytest.raises(SystemExit):
        train.parse_args([arg for arg in argv if arg != "--normal-only-predictors"])


@pytest.mark.parametrize("away", [False, True])
def test_prefix_preserves_shape_public_history_and_unseen_draws(away):
    kinds = set()
    for seed in range(16):
        row = BOUNDARIES[seed % 3]
        seat = (seed // 3) % 4
        wall = partial(deal_near_ready, one_away=away, focus=seat)
        t = practice_table(seed, 169, row, wall, seat, seed)
        o = t.observation
        assert o == practice_table(seed, 169, row, wall, seat, seed).observation
        assert (t.turn, t.dealer, t.round, t.honba) == (seat, row[0] % 4, *row[:2])
        assert (
            t.start_scores == row[2:]
            and sum(t.scores()) + 1000 * t.board.reach_stick == 100000
        )
        assert o.drawn and len(o.history) == 4 * seed + (seat - t.dealer) % 4
        assert o.remaining == 69 - len(o.history)
        counts = np.bincount(np.array(o.hand[:-1]) // 4, minlength=34)
        assert distance(counts)[0] == int(away)
        ids = list(o.indicators)
        for j, event in enumerate(o.history):
            assert event.kind == "discard" and event.seat == (t.dealer + j) % 4
            assert event.drawn == t.log[j]["tsumogiri"]
            kinds.add(event.drawn)
            ids.extend(event.tiles)
        for player in t.board.players:
            ids.extend(player.hand)
        game = t._state.game
        ids.extend(game.mahjong_tiles[game.tile_index :])
        assert sorted(ids) == list(range(136))
        initial = Table((), seed, 169, wall_transform=wall)
        next_draw = game.tile_index - 1
        np.testing.assert_array_equal(
            game.mahjong_tiles[next_draw:],
            initial._state.game.mahjong_tiles[next_draw:],
        )
    assert kinds == {True, False}


def test_drill_records_only_focus_decisions_and_comparisons():
    p = policy("WH")
    labels = {}

    def first(model, obs, draws, forecast, *, actor_only=False):
        assert not forecast
        return [(0,) if actor_only else (0, 0.0, 0.0, None) for _ in obs]

    # A late hand limits setup cost while exercising the full PRISM path.
    seed = 1279
    paths, stats = train.play(
        p,
        [seed],
        game_type=169,
        start="tenpai",
        round_rewards=True,
        contexts={seed: BOUNDARIES[1]},
        focus_only=True,
        single_round=True,
        supervision=labels,
        record_grp=True,
        predict=first,
        branches_per_match=1,
        prism_selection=True,
        paired_walls=True,
        rival=policy("WH"),
    )
    assert len(paths) == stats["seat_rounds"] == stats["branch_pairs"] == 1
    assert stats["practice_start.discards"] >= 48
    assert "grp" not in stats and "forecast_samples" not in stats
    assert list(labels) == [("branch", id(paths[0].steps[0].obs))]


@pytest.mark.parametrize("experiment", ["WH", "WI", "WT", "WU"])
def test_no_predictor_or_replay_drift_after_real_adam_step(
    monkeypatch, tmp_path, experiment
):
    cmd = recipe.command(
        "public_players_forecast_critic", "train", experiment=experiment, workers=1
    )
    ap, args = train.parse_args(cmd[4:])
    args.out = tmp_path / "run"
    args.schedule_updates, args.updates = args.updates, 4
    args.threads = torch.get_num_threads()
    args.save_every, args.league_size = 1, 0
    args.replay_batch = 2
    args.replay_steps = args.epochs = 1
    monkeypatch.setattr(train, "parse_args", lambda: (ap, args))
    # Jump forward to the first post-curriculum update for the fourth batch.
    scheduled = train.scheduled_start
    monkeypatch.setattr(
        train, "scheduled_start", lambda args, i: scheduled(args, 329 if i == 4 else i)
    )
    snapshots = []

    # Keep collection short. Exercise the real training loop, including Adam
    # momentum and a populated ring before two consecutive practice updates.
    def collect(p, seeds, *, supervision, start, **kw):
        normal = start == "normal"
        assert kw["focus_only"] != normal and bool(kw["contexts"]) != normal
        assert not supervision
        seed = seeds[0]
        t = Table((), seed, 169)
        while t.choices[0].kind == "pass":
            t.play(0)
        o = p.encode(t.observation)
        if normal:
            supervision[id(o)] = opponents.discard_targets(
                t.board,
                t.observation,
                points=True,
                public_players=True,
                calls=True,
                opponent_tiles=True,
                rank_changes=True,
                turn_forecasts=p.turn_forecasts,
            )
            labels = hand_forecast.RoundLabels(turn_forecasts=p.turn_forecasts)
            labels.record(o, 0, t)
            labels.settle([], 0, supervision)
        stats = {"env_steps": 1}
        if normal:
            stats["grp"] = [{"seed": seed, "boundaries": BOUNDARIES}]
            if args.review_predictor_errors:
                stats["yaku_samples"] = []
        assert (kw["yaku_focus"] is not None) == (
            normal and args.review_predictor_errors
        )
        return [Rollout((PolicyStep(o, 0, 0.2, -2.0, 0.0),), 0.0, True, False)], stats

    def snapshot(payload, path):
        replay = payload["aux_replay"]
        snapshots.append(
            (
                {k: v.clone() for k, v in payload["policy"].items()},
                replay["cursor"],
                replay["rng"],
                replay.get("packed"),
            )
        )
        path.touch()

    monkeypatch.setattr(train, "play", collect)
    monkeypatch.setattr(torch, "save", snapshot)
    with torch.random.fork_rng(devices=[]):
        train.main()
    rows = list(map(json.loads, (args.out / "metrics.jsonl").read_text().splitlines()))
    assert [r["predictor_update"] for r in rows] == [1, 0, 0, 1]
    assert [r["replay_draws"] for r in rows] == [2, 0, 0, 2]
    assert [r["replay_size"] for r in rows] == [1, 1, 1, 2]
    assert [r["normal_matches_seen"] for r in rows] == [1, 1, 1, 2]
    assert ["aux_forecast" in r for r in rows] == [True, False, False, True]
    initial, trained, first, second, graduated = snapshots
    own = "calibration." if args.calculated_hand else "hand_observer."
    for prefix in (own, "opponents.ready_wait.", "public_encoder."):
        for other in (initial, graduated):
            assert any(
                not torch.equal(w, trained[0][k])
                for k, w in other[0].items()
                if k.startswith(prefix)
            )
    for snap in (first, second):
        assert snap[1:3] == trained[1:3] and torch.equal(snap[3], trained[3])
        for k, w in trained[0].items():
            if k.startswith(
                (
                    "opponents.advice.",
                    "opponents.calls.project.",
                    "player_forecast.project.",
                    "player_forecast.yaku_project.",
                )
            ):
                continue  # Actor-side projections of detached estimates.
            if k.startswith(
                (
                    "public_",
                    "opponents.",
                    "hand_observer.",
                    "calibration.",
                    "opponent_scores.",
                    "player_forecast.",
                    "open_hand.",
                    "placement_",
                )
            ):
                assert torch.equal(w, snap[0][k]), k
        for tower in ("encoder.", "critic_encoder."):
            assert any(
                not torch.equal(w, snap[0][k])
                for k, w in trained[0].items()
                if k.startswith(tower)
            )
