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


@pytest.mark.parametrize("active", [0, 3, 19])
def test_only_copy_relevant_preview_rows(active):
    status = np.full((24, 22), 3 << 34, dtype=np.int64)
    indices = np.random.default_rng(432).permutation(len(status))[:active]
    status[indices, 1] = (1 + indices % 2) << 34
    draws = torch.zeros(24, 34, 105, dtype=torch.int64)
    draws[indices] = torch.arange(1, active + 1)[:, None, None]
    np.testing.assert_array_equal(
        wt_kernels._future_to_host(draws, status), draws.numpy()
    )


def test_kernel_error_names_operation():
    with pytest.raises(RuntimeError, match=r"cuModuleLoadData.*code 222"):
        wt_kernels._ok((222, None), "cuModuleLoadData(sm_90, cuda:0)")
