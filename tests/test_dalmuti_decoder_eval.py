"""Later runs must compare two new policies on the same 6,000-deal reference."""

import json

import pytest

from scripts.dalmuti_decoder_eval import reference, summarize
from scripts.dalmuti_slot_eval import compare
from scripts.dalmuti_standings import decoder_steps, slot_ablations


def test_standings_do_not_mix_unmatched_slot_results(tmp_path):
    paired = tmp_path / "paired-00001200" / "summary.json"
    fixed = tmp_path / "fixed-eval-00001200" / "summary.json"
    paired.parent.mkdir()
    fixed.parent.mkdir()
    ref = {"league": "a", "all": {"games": 2700, "arms": {"sample": {"wins": 947}}}}
    paired.write_text(json.dumps(ref))
    ref["all"]["arms"]["fixed"] = {"wins": 947}
    ref.update(training_deals_per_seed=12000, fixed_minus_sample={"changed_places": 0})
    fixed.write_text(json.dumps(ref))
    rows = slot_ablations(
        tmp_path, tmp_path, None, {12000: {"sample": {"slots": {"changed": 1}}}}
    )
    assert rows[0]["changes"] == 1
    assert rows[1]["places"] == 0
    ref["league"] = "b"
    fixed.write_text(json.dumps(ref))
    with pytest.raises(ValueError, match="unmatched comparison"):
        slot_ablations(tmp_path, tmp_path, None, {})


def test_slot_ablation_keeps_pairs_even_when_totals_match():
    rows = [
        {"players": 5, "arms": {"film": {"place": a}, "neutral": {"place": b}}}
        for a, b in [(1, 3), (3, 1), (5, 5)]
    ]
    result = compare(rows, "film", "neutral")
    assert result["changed_places"] == 2
    assert result["mean"]["delta"] == 0
    assert result["first"]["ci"][0] < 0 < result["first"]["ci"][1]
    assert result["last"]["ci"] == [0.0, 0.0]


def test_reference_for_continuations(tmp_path):
    root = tmp_path / "decoder"
    baseline = tmp_path / "sample"
    assert reference(root, baseline, 0) == baseline / "paired-00000020"
    assert reference(root, baseline, 600) == baseline / "paired-00000600"
    assert reference(root, baseline, 1200) == root / "paired-00000600"
    for suffix in ("00001200", "00000600", "00000800", "notastep"):
        (root / f"paired-{suffix}").mkdir(parents=True)
    assert decoder_steps(root) == [600, 800, 1200]


def test_separate_movement_and_growth_against_each_policy(tmp_path):
    source = tmp_path / "paired-00000600"
    dest = tmp_path / "paired-00000700"
    source.mkdir()
    dest.mkdir()
    (source / "summary.json").write_text(json.dumps({"league": "test"}))
    for seed in range(1, 4):
        for j in range(3):
            start = 2**56 + 2**32 + seed * 2**22 + j * 300
            for folder, sample_won in ((source, True), (dest, False)):
                rows = [
                    {
                        "seed": start + i,
                        "players": 4 + i % 5,
                        "start": 1,
                        "arms": {
                            "sample": {"place": 1 if sample_won else 4 + i % 5},
                            "decoder": {"place": 4 + i % 5 if sample_won else 1},
                        },
                    }
                    for i in range(300)
                ]
                (folder / f"eval-{seed}-{j}.json").write_text(json.dumps(rows))
            (dest / f"moves-{seed}-{j}.json").write_text("[[[2,2],[],[2]]]")
            (dest / f"sample-moves-{seed}-{j}.json").write_text("[[[2,2],[],[2,2]]]")
    result = summarize(dest, source, 700)
    assert result["training_deals_per_seed"] == 7000
    assert result["decoder_minus_sample"]["first"]["delta"] == 1.0
    assert result["change_from_6000"]["sample"]["first"]["delta"] == -1.0
    assert result["change_from_6000"]["decoder"]["first"]["delta"] == 1.0
    assert result["change_from_6000"]["decoder"]["mean"]["delta"] == -5.0
    assert result["change_from_6000"]["decoder"]["last"]["ci"] == [-1.0, -1.0]
    assert result["decoder_minus_sample"]["mean"]["delta"] == -5.0
    assert result["decoder_minus_sample"]["last"]["delta"] == -1.0
    assert result["decoder_moves"]["rates"]["lead.max_for_rank"]["hits"] == 0
    assert result["sample_moves"]["rates"]["lead.max_for_rank"]["hits"] == 9
    rows[0]["start"] = 2
    (dest / "eval-3-2.json").write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="unmatched reference"):
        summarize(dest, source, 700)


def test_epsilon_probe_has_no_exploration_floor_or_hidden_cards():
    import torch

    from experiments.dalmuti_dual import SampledHandPolicy
    from scripts.dalmuti_epsilon_report import TARGET, measure, panel

    observations = panel()
    assert len(observations) == 97
    assert all(TARGET in obs.choices and 13 not in obs.hand for obs in observations)
    assert observations[0].given == (9, 11)
    model = SampledHandPolicy(
        width=16, layers=1, decoder_layers=1, strategy_film=True
    ).eval()
    sample = observations[:3]
    with torch.inference_mode(), model.exploration(0.8):
        result = measure(model, sample)
        logits, _ = model(model._inputs(sample))
    exact = [
        p[o.choices.index(TARGET)].item()
        for o, p in zip(sample, logits.softmax(-1), strict=True)
    ]
    assert result["case_114"] == pytest.approx(exact[0])
    assert result["panel_mean"] == pytest.approx(sum(exact[1:]) / 2)
    assert result["panel_size"] == 2
