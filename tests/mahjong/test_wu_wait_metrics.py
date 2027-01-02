"""Check archived WU wait predictions against independently constructed waits."""

import numpy as np

from experiments import mahjong_wu_analysis as analysis
from experiments import mahjong_wu_audit as audit
from experiments import mahjong_wu_backfill as backfill
from experiments import mahjong_wu_display as display
from experiments import mahjong_wu_monitor as monitor
from experiments.mahjong_wu_review import digest
from vlm_rl.envs.mahjong import opponents as op
from vlm_rl.envs.mahjong import wait_profiles as wp


def test_archived_wait_metrics(tmp_path, capsys):
    src, path = tmp_path / "game", tmp_path / "audit.npz"
    src.write_bytes(b"game")
    labels = np.zeros((5, 4, 205), np.int16)
    labels[:, 0, 0] = 1
    labels[:, 0, op.STAGE] = [1, 7, 2, 3, 4]
    # Two-sided wait, a seven-pairs single, then three excluded decisions.
    for i in range(5):
        hand, waits = (
            ([0, 8, 9, 17, 18, 26] * 2 + [27], [27])
            if i == 1
            else ([0, 9, 18] * 3 + [27, 27, 3, 4], [2, 5])
        )
        labels[i, 0, op.COUNT_START : op.ROUTE_START] = np.bincount(hand, minlength=34)
        labels[i, 0, np.array(waits) + 1] = 1
    whole = np.zeros((5, 4, 7), np.float32)
    whole[:2, 1, 0] = [2, -2]
    river = np.zeros((5, 4, 34), np.int16)
    river[:, 1] = wp.river_codes((2, 8), 2)
    identity = {"oracle": False}
    np.savez(
        path,
        meta=audit.encoded(dict(identity, game_sha256=digest(src))),
        positions=audit.encoded(
            [{"voluntary": i != 3, "wu": i != 4} for i in range(5)]
        ),
        labels=labels,
        **{
            "wait.shape_logits": np.zeros((5, 4, 34, 7), np.float32),
            "wait.whole_logits": whole,
            "wait.position_logits": np.zeros((5, 4, 8), np.float32),
            "wait.river_codes": river,
        },
    )
    metrics = backfill.wait_metrics([(src, path, identity, {})])
    assert metrics.keys() == display.WAIT_LABELS.keys()
    assert metrics["wait_whole_ryanmen"]["n"] == 2
    assert metrics["wait_whole_ryanmen"]["positive"] == 1
    assert metrics["wait_whole_ryanmen"]["auc"] == 1
    assert metrics["wait_face_ryanmen"]["n"] == 3
    assert metrics["wait_face_ryanmen"]["positive"] == 2
    for key in ("wait_pos_river", "wait_whole_tanki", "wait_whole_chiitoitsu"):
        assert metrics[key]["positive"] == 1
    row = {"opponent": "epsilon", "step": 1, "audit": {"profiles": {"predictor": {}}}}
    assert analysis.needs_waits(row)
    row["wait_metrics"] = metrics
    assert not analysis.needs_waits(row)
    for detail in (False, True):
        monitor.predictions(
            [{"start": "normal", "iteration": 1, "predictor_metrics": metrics}],
            "predictor",
            detail,
        )
        train = capsys.readouterr().out
        analysis.show_waits([row], detail)
        for output in (train, capsys.readouterr().out):
            assert "양면" in output and "버림패 후리텐" in output
            if not detail:
                assert "대기 위치 AUC" in output
                for label in (
                    "자패",
                    "완전 스지",
                    "반스지",
                    "무스지",
                    "선언패 스지",
                    "옆패",
                    "옆옆패",
                ):
                    assert label in output
            assert ("대기패별·양면" in output) == detail
            assert ("대기 위치·옆패" in output) == detail
