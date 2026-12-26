"""Check the native rule backend against the original public event protocol."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments import mahjong_aux_replay as replay
from experiments.mahjong_curriculum import pao_table
from experiments.mahjong_parallel import _copy_results, infer
from experiments.mahjong_wu_compat import _compare
from vlm_rl.envs.mahjong import wt_batch, wu_turn
from vlm_rl.envs.mahjong.policy import encode

from .test_open_yaku import pon_offer
from .test_riichi_kan import after_riichi, deal, discard_draw
from .test_t_inputs import policy


@pytest.mark.parametrize("size", [0, 2, 5, 18, 33])
@pytest.mark.parametrize("initial", [0, 3, 7])
def test_collect_does_not_compress_overwritten_examples(monkeypatch, size, initial):
    old = replay.AuxiliaryReplay(5, 42, compact=True)
    new = replay.AuxiliaryReplay(5, 42, compact=True)
    template = encode(pon_offer(31).observation)
    initial_row = replay.Example(template, None, np.zeros((2, 2), np.int8))
    for _ in range(initial):
        old.add(initial_row)
        new.add(initial_row)
    steps = []
    labels = {}
    for i in range(size):
        o = replace(template, state=template.state + i)
        labels[("open", id(o))] = initial_row.opened
        labels["risk_error", id(o)] = i % 3 == 0
        old.add(replay.Example(o, None, initial_row.opened), risk_error=i % 3 == 0)
        steps.extend((SimpleNamespace(obs=o), SimpleNamespace(obs=template)))
    calls = []
    original = replay.compress

    def counted(row):
        calls.append(1)
        return original(row)

    monkeypatch.setattr(replay, "compress", counted)
    new.collect(
        [SimpleNamespace(steps=steps[:5]), SimpleNamespace(steps=steps[5:])], labels
    )
    assert len(calls) == min(size, 5)
    assert old.cursor == new.cursor and old.rows == new.rows
    if new.rows:
        np.testing.assert_array_equal(new.probabilities(), old.probabilities())
        restored = replay.AuxiliaryReplay.restore(new.state_dict())
        assert restored.rows == old.rows and restored.cursor == old.cursor


def test_single_result_download_has_no_dtype_or_alignment_loss():
    fields = (
        torch.arange(3),
        torch.arange(3, dtype=torch.float32),
        None,
        torch.tensor([1.122222222222222], dtype=torch.float64),
        torch.zeros((3, 5), dtype=torch.int16),
        torch.tensor([True]),
        torch.arange(10, dtype=torch.float32).view(1, -1)[:, 4],
    )
    for left, right in zip(fields, _copy_results(fields), strict=True):
        if left is None:
            assert right is None
        else:
            torch.testing.assert_close(left, right, rtol=0, atol=0)


@pytest.mark.parametrize("rules", ["tenhou", "majsoul"])
@pytest.mark.parametrize("winners", [(1, 2), (2, 3), (1, 2, 3)])
def test_last_ron_response_pays_only_once(rules, winners):
    def table():
        hands = [
            v
            for start in (0, 6, 12)
            for v in [*(f for f in range(start, start + 6) for _ in range(2)), 31]
        ]
        t = deal(
            [0, 2, 3, 5, 6, 7, 9, 11, 13, 15, 17, 21, 23], [31], hands, rules=rules
        )
        t.board.combo = t.honba = 2
        t.board.reach_stick = 3
        discard_draw(t, 0)
        return t

    a, b = table(), table()
    with wt_batch.feature_backend("cpu"):
        for seat in (1, 2, 3):
            i = int(seat in winners)
            a.play(i)
            wu_turn.play_batch([(b, i)])
            _compare(a, b, seat)
    assert a.result is not None


@pytest.mark.parametrize("check", [True, False])
def test_riichi_tsumo_and_kan_after_declaration(check):
    for tile in (20, 27):
        a, b = after_riichi(tile), after_riichi(tile)
        with wt_batch.feature_backend("cpu", check):
            a.play(1)
            wu_turn.play_batch([(b, 1)])
            _compare(a, b, tile)


@pytest.mark.parametrize("rule", ["tenhou", "majsoul"])
def test_pao_and_last_wall_inputs_match_every_field(rule):
    m = policy("WU").eval()
    rows = [
        pao_table(0, 169, True, winds=w, control=False, rules=rule)[0].observation
        for w in (True, False)
    ]
    rows += [replace(o, remaining=n) for o in list(rows) for n in range(5)]
    with torch.inference_mode(), wt_batch.feature_backend("cpu", True):
        inputs = m._inputs(rows)
        assert inputs[10][:2, 14:].any()


def test_native_inference_defense_uses_same_safety_bits():
    m = policy("WU").eval()
    rows = [
        pao_table(i, 169, True, winds=False, control=False, rules="tenhou")[
            0
        ].observation
        for i in range(3)
    ]
    with torch.inference_mode(), wt_batch.feature_backend("cpu", True):
        obs = wt_batch.encode_batch(m, rows)
        actual = infer(m, obs, [0.25] * 3, "defense")
        assert len(actual) == 3
        for _, _, _, (_, signal) in actual:
            assert signal[0].shape == (14,)


def test_one_transfer_matches_21_input_layout():
    from experiments.mahjong_wu_compat import fixtures
    from vlm_rl.envs.mahjong import wu_transfer

    model = policy("WU").eval()
    with torch.inference_mode(), wt_batch.feature_backend("cpu", True):
        all_rows = wt_batch.encode_batch(model, [t.observation for t in fixtures()])
        for batch in (
            list(all_rows),
            [replay.narrow(o) for o in all_rows],
            [all_rows[-1]],
        ):
            expected = model._inputs(batch)
            base = list(expected[:12])
            for i, name in (
                (1, "tokens"),
                (2, "choices"),
                (6, "candidates"),
                (7, "outcomes"),
            ):
                dtype = torch.from_numpy(getattr(batch[0], name)).dtype
                base[i] = base[i].to(dtype)
            codes = np.zeros(
                (len(batch), max(len(o.wait_codes) for o in batch), 34), np.int16
            )
            for i, o in enumerate(batch):
                codes[i, : len(o.wait_codes)] = o.wait_codes
            actual = wu_transfer.upload(batch, base, codes, "cpu")
            assert len(actual) == len(expected) == 21
            for x, y in zip(actual, expected, strict=True):
                torch.testing.assert_close(x, y, rtol=0, atol=0)


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_physical_replies_and_greedy_cuts_match_scalar_reference(backend):
    from experiments.mahjong_wu_compat import response_views
    from vlm_rl.envs.mahjong import latency

    if backend == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    model = policy("WU").eval().to(backend)
    views = list(response_views())
    with torch.inference_mode(), latency.collect() as timer:
        timer.start("replies")
        with wt_batch.feature_backend(backend, True):
            encoded = wt_batch.encode_batch(model, views)
            assert timer.native["replies"] > 0
            assert encoded.packed_discard.responses
            assert any((o.choices[:, 0] == 0).any() for o in encoded)
            actual = model._inputs(encoded)
        reference = model._inputs(views, fused_upload=False)
        for x, y in zip(actual, reference, strict=True):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
