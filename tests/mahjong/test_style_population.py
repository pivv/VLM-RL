"""Public-only conditional call probe. No machine-specific files required."""

import gzip
from io import BytesIO
import json
from random import Random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments import mahjong_style_population as population
from experiments.mahjong_style_curve import pooled, rate_control
from experiments.mahjong_style_population import tail_offset
from experiments.mahjong_style_decisions import decisions
from experiments.mahjong_style_fit import History, MODES, equal_players, interval


def test_binary_pairs_from_end():
    f = BytesIO(b"abc\r\r\n1\n234\n")
    assert tail_offset(f, 2) == 6
    assert tail_offset(f, 3) == 0
    with pytest.raises(ValueError):
        tail_offset(BytesIO(b"partial"), 2)


def response(call):
    # 1m can be called for chi by the next seat or pon by the opposite seat.
    events = [
        (
            "init",
            False,
            [132],
            [[12, 16], [4, 8, 20], [0, 1, 24], [73]],
            [],
            [],
            0,
            0,
            0,
            0,
            [250] * 4,
        ),
        ("tuvw", 0, 2),
        ("defg", 0, 2, None),
    ]
    if call:
        events.append(("n", "pon", 2, (0, 2, [0, 1, 2])))
    else:
        events.append(("tuvw", 1, 25))
    return list(decisions(events, Random(4), 1.0))


def test_censor_intercepted_chi_and_do_not_encode_response():
    accepted = response(True)
    passed = response(False)
    assert [(r[0], r[-1]) for r in accepted] == [(2, 1)]
    assert [(r[0], r[-1]) for r in passed] == [(1, 0), (2, 0)]
    for i in (2, 3, 4):
        np.testing.assert_array_equal(accepted[0][i], passed[1][i])
    assert accepted[0][2][20:54].sum() == 0
    assert accepted[0][2][54:88].sum() == 0.5  # indicator and discard


@pytest.mark.parametrize("mode", MODES)
def test_no_individual_history_exactly_preserves_cold_logits(mode):
    model = History(mode)
    context = torch.randn(4, 64)
    h = torch.zeros(4, 128, 12)
    assert torch.allclose(model(h, context), torch.zeros(4), atol=1e-6)
    h[:, 0, 0] = 15
    model(h, context).sum().backward()
    assert model.past.encode[0].weight.grad.abs().sum() > 0
    if mode == "query128":
        assert model.query.weight.grad.abs().sum() > 0


def test_cluster_resampling_keeps_every_decision_of_a_player_together():
    diff = np.array([0.1, -0.1, 0.3, -0.3])
    assert interval(diff, [1, 1, 2, 2]) == [0.0, 0.0]


def test_player_average_is_not_domination_by_frequent_player():
    result = equal_players(np.array([0.2, 0.2, 0.2, -0.2]), [1, 1, 1, 2])
    assert result["brier_reduction"] == 0.0


def test_history_length_keeps_recent_hands_and_masks_older_ones():
    head = History("pool128")
    h = torch.randint(1, 8, (4, 16, 12), dtype=torch.uint8)
    expected = pooled(head, h, 4)
    h[:, 4:] = 100
    torch.testing.assert_close(pooled(head, h, 4), expected)
    torch.testing.assert_close(pooled(head, h, 0), torch.zeros(4))
    h[:, :4] = 0
    torch.testing.assert_close(pooled(head, h, 4), torch.zeros(4))


def test_public_call_frequency_fit_uses_no_test_labels():
    h = torch.zeros((2, 128, 12), dtype=torch.uint8)
    h[:, :, 0] = 14
    h[0, :32, 11] = 4
    h[1, :64, 11] = 6
    train = SimpleNamespace(
        history=h,
        true=torch.arange(2).repeat_interleave(4),
        logits=torch.zeros(8),
        y=torch.tensor([0, 0, 0, 1, 0, 1, 1, 1]),
    )
    test = SimpleNamespace(
        history=h,
        true=torch.tensor([0, 1]),
        other=torch.tensor([1, 0]),
        logits=torch.zeros(2),
    )
    result = rate_control(train, test)
    np.testing.assert_allclose(result["offset"], [0.5, 0.5])
    np.testing.assert_allclose(result["rate"], [0.25, 0.75])
    np.testing.assert_allclose(result["rate_rotate"], [0.75, 0.25])


def test_no_same_minute_or_future_hands_in_profiles(monkeypatch, tmp_path):
    ids = ("a", "b", "c", "d")

    def fake_rows(items, workers):
        for i, stamp in ((3, 100), (4, 100), (5, 101)):
            yield i, stamp, ids, [tuple(((i,),) for _ in ids)], []

    monkeypatch.setattr(population, "parsed", fake_rows)
    monkeypatch.setattr(population, "choose_group", lambda name: "fit")
    directory = tmp_path / "probe"
    population.build(tmp_path, directory, tail=14)
    with gzip.open(directory / "fit.jsonl.gz", "rt") as f:
        now, later = map(json.loads, f)
    assert now["previous"] == [[], [], [], []]
    assert later["previous"] == [[[4]]] * 4
