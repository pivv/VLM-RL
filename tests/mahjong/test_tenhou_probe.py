"""Small in-memory examples. Real player identifiers are never test fixtures."""

import gzip
import json

from experiments.mahjong_tenhou_archive import archive, meld
from experiments.mahjong_tenhou_probe import snapshot
from .test_riichi_kan import READY, deal


def test_history_uses_earlier_matches_and_tracks_identity_across_seats(tmp_path):
    def game(names, draw):
        seats = " ".join(f'n{i}="{n}"' for i, n in enumerate(names))
        init = " ".join(f'hai{i}="0"' for i in range(4))
        return (
            f'<mjloggm><go type="169"/><un {seats}/><init {init} '
            'oya="0" seed="0,0,0,1,1,108" ten="250,250,250,250"/>'
            f"<t{draw}/><d{draw}/><ryuukyoku/></mjloggm>\n"
        ).encode()

    directory = tmp_path
    (directory / "logs.txt").write_bytes(
        game(["first", "next", "a", "b"], 132)
        + game(["next", "first", "a", "b"], 4)
        + game(["b", "next", "first", "a"], 12)
    )
    (directory / "log_links.txt").write_bytes(
        b"12:10 log=2023010112 first next a b\r\r\n" * 2
        + b"12:11 log=2023010112 first next a b\r\r\n"
    )
    path = tmp_path / "sample.jsonl.gz"
    stats = archive(directory, path, warmup=0, matches=3)
    assert stats["matches"] == 3
    with gzip.open(path, "rt") as f:
        data = f.read()
    rows = [json.loads(line) for line in data.splitlines()]
    assert rows[0]["history"] == rows[1]["history"] == [[]] * 4
    assert rows[2]["history"][1][0][2:4] == [1, 0]
    assert all(count == [0, 0, 0] for r in rows[:2] for count in r["past_counts"])
    assert all(count == [1, 0, 0] for count in rows[2]["past_counts"])
    assert all(row["evaluation_only"] for row in rows)
    assert "next" not in data and "2023010112" not in data


def test_current_choice_and_private_draw_not_exposed():
    obs = deal(READY, [23]).observation
    rest = sorted(set(range(136)) - set(obs.hand))
    indicator = rest.pop()
    hands = [list(obs.hand[:-1]), rest[:13], rest[13:26], rest[26:39]]
    events = [
        ["init", False, [indicator], hands, [], [], 0, 0, 0, 0, [250] * 4],
        ["tuvw", 0, obs.hand[-1]],
        ["defg", 0, obs.hand[0], None],
    ]
    row = dict(game_type=169, first=events, history=[[]] * 4)
    view, _, _, _ = snapshot(row, 0)
    events.insert(2, ["reach", 0, 1])
    events[-1][2] = obs.hand[-1]
    assert snapshot(row, 0)[0] == view
    assert not view.history and not view.seats[0].reached
    assert not snapshot(row, 3)


def test_meld_keeps_called_physical_copy_and_source():
    assert meld(1, 4 | 3) == ("n", "chi", 1, (0, 0, [0, 4, 8]))
    assert meld(0, 8 | 2) == ("n", "pon", 0, (2, 0, [1, 2, 3]))
    assert meld(0, 16 | 2) == ("n", "chakan", 0, (2, 0, [1, 2, 3, 0]))
    assert meld(0, 1 | (23 << 8)) == ("n", "daiminkan", 0, (1, 3, [20, 21, 22, 23]))
    assert meld(0, 22 << 8) == ("n", "ankan", 0, (0, -1, [20, 21, 22, 23]))


def test_frozen_observer_ablation_preserves_targets_and_scores_without_history():
    import numpy as np
    import torch
    from experiments.mahjong_observer_eval import Metrics
    from experiments.mahjong_observer_fit import model
    from experiments.mahjong_tenhou_probe import score
    from vlm_rl.envs.mahjong.opponents import discard_targets

    table = deal([3, 4, 5, 6, 7, 8, 12, 13, 14, 21, 22, 23, 33], [20], south=READY)
    obs = table.observation
    target = discard_targets(
        table.board,
        obs,
        points=True,
        public_players=True,
        calls=True,
        opponent_tiles=True,
        rank_changes=True,
        turn_forecasts=True,
    )
    policy = model("wn", 1222).eval()
    metrics = {k: Metrics() for k in ("correct", "rotate", "clear")}
    with torch.inference_mode():
        score(
            policy,
            [(policy.encode(obs), target, 0, np.zeros(3))],
            metrics,
            extended=True,
        )
    result = metrics["correct"].report()
    assert result["shape.penchan"]["positive"] >= 1
    assert result["held"]["rows"] == 3 * 34
    assert result == metrics["rotate"].report() == metrics["clear"].report()
