"""The portable WT backend must produce the exact existing rollout schema."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from experiments import mahjong_yaku_drills as yaku
from experiments.mahjong_call_drills import call_table
from experiments.mahjong_decision_drills import DRILLS, decision_table
from experiments.mahjong_ppo import parse_args, training_config
from experiments.mahjong_recipe import command
from vlm_rl.envs.mahjong import wt_batch, wt_kernels
from vlm_rl.envs.mahjong.hands import ORPHANS

from .test_riichi_kan import READY, added_kan, after_riichi, deal
from .test_t_inputs import policy


@pytest.fixture(scope="module")
def model():
    return policy("WT")


def examples():
    items = [added_kan().observation, after_riichi(31).observation]
    for rules in ("tenhou", "majsoul"):
        for hand in (
            READY,
            ORPHANS,
            [0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8],
            [0, 0, 0, 9, 9, 9, 18, 18, 18, 31, 31, 31, 33],
            [0, 0, 1, 1, 3, 3, 5, 5, 8, 8, 9, 9, 31],
        ):
            items.append(deal(list(hand), [15], rules=rules).observation)
    for i in range(12):
        items.append(call_table(782 + i, 169, i)[0].observation)
    for name in DRILLS:
        items.append(decision_table(8200, 169, name, 8200)[0].observation)
    return items


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_wt_input_logits_and_values(model, backend):
    if backend == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")
    views = examples()
    reference = wt_batch.encode_batch(model, views)
    with wt_batch.feature_backend(backend, check=True):
        candidate = wt_batch.encode_batch(model, views)
    assert wt_batch.prepared() is None
    with torch.no_grad():
        expected = model(model._inputs(reference), action_values=True)
        actual = model(model._inputs(candidate), action_values=True)
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("rules", ["tenhou", "majsoul"])
def test_curriculum_scores_against_original(model, rules):
    with wt_batch.feature_backend("cpu", check=True):
        for earlier in (False, True):
            views = [
                yaku.exercise(782 + k, 169, k, earlier, rules=rules)[0].observation
                for k in yaku.CATALOGUE
            ]
            wt_batch.encode_batch(model, views)


def test_detect_corruption_and_restore_context(model, monkeypatch):
    obs = deal(READY, [33]).observation
    encoded = model.encode(obs)
    with pytest.raises(ValueError, match="lane 5 field offer"):
        wt_batch.compare(encoded, replace(encoded, offer=999), 5)
    run = wt_kernels.run

    def broken(*args):
        out, switches, extra = run(*args)
        out[:, 1] = 8 << 34
        return out, switches, extra

    with wt_batch.feature_backend("cpu", True):
        monkeypatch.setattr(wt_kernels, "run", broken)
        with pytest.raises(ValueError, match="lane 0"):
            wt_batch.encode_batch(model, [obs])
    assert wt_batch.prepared() is None
    np.testing.assert_array_equal(encoded.outcomes, model.encode(obs).outcomes)


def test_separate_cuda_recipe():
    def cfg(**options):
        cmd = command(
            "public_players_forecast_critic",
            "train",
            experiment="WT",
            device="cuda",
            **options,
        )
        return training_config(parse_args(cmd[4:])[1])

    base = cfg()
    new = cfg(batch_features="cuda", jax_tables="gpu")
    assert "batch_features" not in base
    assert new["out"] == base["out"] + "-jax-gpu-features-cuda"
    assert new["updates"] == base["updates"] and new["q_weight"] == base["q_weight"]
    with pytest.raises(ValueError):
        cfg(batch_features="cuda", workers=2)


@pytest.mark.parametrize("n,total", [(1, 1), (3, 4), (19, 25)])
def test_transfer_includes_only_packed_quotes_and_reduced_tokens(n, total):
    raw = torch.empty(wt_kernels._output_bytes(n, total, 2), dtype=torch.uint8)
    device = wt_kernels._output_views(raw, n, total, 2)
    expected = [
        torch.arange(n * 22).view(n, 22),
        torch.arange(n * 34 * 105).view(n, 34, 105)[:, :, 103:],
        torch.full((n, wt_kernels.TOKEN_FIELDS), -3000, dtype=torch.int16),
        torch.full((total, 35, wt_kernels.EDIT_WIDTH), -5, dtype=torch.int8),
        torch.full((2, 5, 34), 7, dtype=torch.uint8),
    ]
    for view, values in zip(device, expected, strict=True):
        view.copy_(values)
    for view, values in zip(
        wt_kernels._output_views(raw.clone(), n, total, 2), expected, strict=True
    ):
        torch.testing.assert_close(view, values)


def test_kernel_error_names_operation():
    with pytest.raises(RuntimeError, match=r"cuModuleLoadData.*code 222"):
        wt_kernels._ok((222, None), "cuModuleLoadData(sm_90, cuda:0)")


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_wu_tokens_match_oracle_with_calls_and_table_history(backend, monkeypatch):
    from random import Random

    from play.mahjong.table import Table
    from vlm_rl.envs.mahjong import safety, wait_profiles

    if backend == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")
    model = policy("WU").to(backend).eval()
    rng = Random(124)
    views = examples()
    for i in range(8):
        table = Table((), 1222 + i, 169)
        views.append(table.observation)
        for _ in range(8 * i + 2):
            table.play(rng.randrange(len(table.choices)))
            if table.phase == "round":
                table.deal()
        views.append(table.observation)
    # All fields, including previews for discarded call alternatives, are
    # compared with the unbatched encoder by check=True.
    original = wait_profiles.current_batch
    checked = []

    def check_standing(obs, *args):
        actual = original(obs, *args)
        reference = np.stack([wait_profiles.current_codes(o) for o in obs])
        np.testing.assert_array_equal(actual.cpu().numpy(), reference)
        checked.append(len(obs))
        return actual

    monkeypatch.setattr(wait_profiles, "current_batch", check_standing)
    with torch.no_grad(), wt_batch.feature_backend(backend, check=True):
        encoded = wt_batch.encode_batch(model, views)
        model._inputs(encoded)
        batch = wt_batch._prepare(views, backend)
    assert len(views) in checked
    for obs in views:
        codes = batch.safety[id(obs)]
        np.testing.assert_array_equal(
            codes[:4], np.roll(safety.face_safety(obs), -obs.seat, axis=0)
        )
        np.testing.assert_array_equal(
            (codes[4] >> np.arange(4)[:, None]) & 1, safety.reserve_faces(obs)
        )


def test_wu_token_kernel_offsets_follow_training_schema():
    from vlm_rl.envs.mahjong import draw_belief, draw_recovery
    from vlm_rl.envs.mahjong import yaku_distance as yd

    assert (yd.KNOWN, yd.SHANTEN, yd.CLOSED, yd.YAKUHAI) == (14, 15, 16, 18)
    assert (yd.WIDTH, yd.IMPROVING, yd.WAIT_END, yd.CALL_END, yd.EXTENDED_END) == (
        81,
        111,
        151,
        158,
        169,
    )
    assert (draw_belief.PACKED, draw_recovery.BASIC, draw_recovery.ROUTES) == (
        9,
        22,
        40,
    )
    assert yd.EXTENDED_END + draw_belief.FIELDS + draw_recovery.FIELDS == 232
