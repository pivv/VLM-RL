import hashlib
import sys
from random import Random

import numpy as np
import pytest
import torch

from experiments.mahjong_wu_compat import fixtures
from vlm_rl.envs.mahjong import wt_batch, wu_cubin, wu_wall
from vlm_rl.envs.mahjong.wu_front import Front
from vlm_rl.envs.mahjong.wu_jobs import Layout, Scheduled

from .test_wu_tables import imported


def test_shared_image_key_and_validation(tmp_path, monkeypatch):
    monkeypatch.setenv("WU_CUBIN_CACHE", str(tmp_path))
    monkeypatch.delenv("WU_CUBIN_REQUIRED", raising=False)
    image = b"\x7fELFtest"
    monkeypatch.setattr(wu_cubin, "_build", lambda *a: image)

    def read(source=b"src", flags=(b"-Icpu",), arch=90, version="13"):
        return wu_cubin.cached(arch, source, flags, version, lambda msg: None)

    assert read() == image
    monkeypatch.setenv("WU_CUBIN_REQUIRED", "1")
    assert read(flags=(b"-Igpu",)) == image
    for kw in (
        {"arch": 86},
        {"source": b"changed"},
        {"flags": (b"--opt",)},
        {"version": "14"},
    ):
        with pytest.raises(RuntimeError, match="No verified"):
            read(**kw)
    next(tmp_path.glob("*.cubin")).write_bytes(b"x" * 32 + image)
    with pytest.raises(RuntimeError, match="No verified"):
        read()


def test_cpu_image_is_usable_without_local_nvrtc(tmp_path, monkeypatch):
    monkeypatch.setenv("WU_CUBIN_CACHE", str(tmp_path))
    monkeypatch.setenv("WU_CUBIN_REQUIRED", "1")
    monkeypatch.setitem(sys.modules, "cuda.bindings", None)
    monkeypatch.setattr(wu_cubin, "_build", lambda *a: pytest.fail("unexpected build"))
    options = [
        b"--std=c++17",
        b"--device-as-default-execution-space",
        b"--gpu-architecture=sm_90",
        b"-Icpu-only",
    ]
    path = wu_cubin._image_path(
        tmp_path,
        90,
        wu_cubin._source().encode(),
        options,
        ("13.0.85", "13.0.88", (13, 0)),
    )
    with pytest.raises(RuntimeError, match="empty cache"):
        wu_cubin.compile_cubin(90)
    image = b"\x7fELFtest"
    path.write_bytes(hashlib.sha256(image).digest() + image)
    assert wu_cubin.compile_cubin(90) == image
    with pytest.raises(RuntimeError, match="no image for sm_86"):
        wu_cubin.compile_cubin(86)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(RuntimeError, match="damaged"):
        wu_cubin.compile_cubin(90)


def test_other_cpu_toolchain_receipt_requires_exact_source_flags_and_digest(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("WU_CUBIN_CACHE", str(tmp_path))
    monkeypatch.setenv("WU_CUBIN_REQUIRED", "1")
    monkeypatch.setitem(sys.modules, "cuda.bindings", None)
    version = ("13.0.85", "13.1.115", (13, 1))
    source = wu_cubin._source().encode()
    flags = [
        b"--std=c++17",
        b"--device-as-default-execution-space",
        b"--gpu-architecture=sm_90",
    ]
    path = wu_cubin._image_path(tmp_path, 90, source, flags, version)
    image = b"\x7fELFcustom"
    path.write_bytes(hashlib.sha256(image).digest() + image)
    with pytest.raises(RuntimeError, match="compiler key"):
        wu_cubin.compile_cubin(90)
    receipt = wu_cubin._receipt(tmp_path, 90, source, flags)
    wu_cubin._publish(receipt, version, image)
    assert wu_cubin.compile_cubin(90) == image
    assert wu_cubin._published(receipt, 90, source, flags + [b"--opt"]) is None
    assert wu_cubin._published(receipt, 90, source + b"changed", flags) is None
    wu_cubin._publish(receipt, version, image + b"wrong")
    with pytest.raises(RuntimeError, match="No verified"):
        wu_cubin.compile_cubin(90)


def test_streams_match_python_across_rollover_and_inactive_turns():
    refs = [Random(1222 + i) for i in range(6)]
    bank = wu_wall.Uniforms(refs, "cpu")
    for i in range(360):
        choices = [0, 3, -1 if i % 3 else 4, 5 if i % 2 else 2]
        actual = bank.draw(torch.tensor(choices)).tolist()
        for x, k in zip(actual, choices, strict=True):
            if k >= 0:
                assert x == refs[k].random()


@wt_batch.feature_backend("cpu")
def test_fixed_input_compaction_matches_exact_layout():
    tables = imported(list(fixtures()))
    pool = tables[0].pool
    slots = torch.tensor([t.slot for t in tables])
    walls = torch.tensor([pool.walls.slot[t._state.game] for t in tables])
    group = torch.arange(len(tables)) % 2
    group[-1] = 2
    plan = Scheduled(pool, slots, walls, group, 2, None)
    plan.receive(plan.totals())
    for k in range(2):
        subset = [t for i, t in enumerate(tables) if group[i] == k]
        front = Front(plan, k, len(tables), True)
        layout = front.bind(subset, plan.host[k].tolist())
        expected = Layout(subset, "cpu")
        for field in (
            "rows",
            "views",
            "view_specs",
            "form_specs",
            "meta",
            "positions",
            "history",
            "events",
        ):
            np.testing.assert_array_equal(
                getattr(layout, field), getattr(expected, field), err_msg=field
            )
        # An unexpectedly large group is reissued intact.
        too_large = plan.host[k].tolist()
        too_large[0] = front.cap[1] + 1
        assert front.bind(subset, too_large) is None


def test_prism_pair_shuffle_ties_padding_and_gradients():
    from types import SimpleNamespace

    from experiments import mahjong_counterfactual as cf

    steps = [SimpleNamespace(obs=object()) for _ in range(4)]
    pairs = [
        cf.Comparison(1, 2, -3400, q_target_gap=-17),
        None,
        cf.Comparison(2, 1, 0),
        cf.Comparison(0, 2, 8100),
    ]
    table, n = cf.comparison_bank(
        steps,
        {
            ("branch", id(s.obs)): c
            for s, c in zip(steps, pairs, strict=True)
            if c is not None
        },
        "cpu",
    )
    assert n == 3
    ix = torch.tensor([2, 0, 3, 1])
    x = torch.randn(4, 3)
    x[-1, 0] = -torch.inf
    x.requires_grad_()
    old = [pairs[i] for i in ix]
    for fn, kw in ((cf.preference_sum, {}), (cf.q_gap_sum, {"scale": 8000})):
        expected = fn(x, old, **kw)
        actual = fn(x, table.index_select(0, ix), **kw)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual, x)[0], torch.autograd.grad(expected, x)[0]
        )


def test_shuffled_records_override_scalar_stubs_in_both_gae_traces():
    from vlm_rl import ppo
    from vlm_rl.envs.mahjong import wu_rollout as wr
    from vlm_rl.rollout import PolicyStep, Rollout

    bank = wr.Bank(
        torch.tensor([0]),
        np.zeros((4, 7)),
        np.zeros(1),
        [],
        frozen=torch.tensor(
            [[2, -0.3, 1.1], [1, -2.4, 0.3], [4, -1.6, 1.4], [0, -0.9, 0.0]],
            dtype=torch.float64,
        ),
    )
    steps = [PolicyStep(wr.Row(bank, i), 0, 0, 0, 0) for i in [2, 1, 0, 3]]
    paths = [
        Rollout(tuple(steps[:2]), 1.25, False, True),
        Rollout(tuple(steps[2:]), 0, True, False),
    ]
    values = wr.decisions(steps, "cpu")
    assert values[:, 0].tolist() == [4, 1, 2, 0]
    rewards = torch.tensor([1.0, 0.0, 3.0, -2.0], dtype=torch.float64)
    actual = ppo.rollout_targets(
        paths, steps, ppo.PPO(), 0.7, device="cpu", rewards=rewards, values=values[:, 2]
    )
    expected = ppo.rollout_targets(
        paths,
        [
            PolicyStep(s.obs, 0, float(r), 0, float(v))
            for s, r, v in zip(steps, rewards, values[:, 2], strict=True)
        ],
        ppo.PPO(),
        0.7,
        device="cpu",
    )
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b)


@wt_batch.feature_backend("cpu")
def test_price_schedule_all_views_matches_sparse_execution():
    from vlm_rl.envs.mahjong import wu_resident as wr
    from vlm_rl.envs.mahjong.placement import BONUS
    from vlm_rl.envs.mahjong.wu_jobs import mask_direct

    tables = imported(list(fixtures()))
    layout = Layout(tables, "cpu")
    pool = tables[0].pool
    direct = np.arange(layout.size) % 3 == 0
    order = np.argsort(direct, kind="stable").astype(np.int32)
    n = int((~direct).sum())
    starts = np.zeros(layout.size + 1, np.int32)
    starts[1:] = np.cumsum(layout.meta[order, 24])
    cap = 53 * len(tables) + 28 * (layout.size - len(tables))
    assert starts[-1] <= cap

    def jobs(count):
        contexts = np.zeros((count, 26), np.int32)
        cuts = np.zeros((cap, 13), np.int32)
        wr.run(
            pool,
            "wu_price_jobs",
            count,
            layout.view_specs,
            layout.meta,
            layout.form_specs,
            layout.positions,
            order,
            starts,
            np.asarray(BONUS, np.int32),
            contexts,
            cuts,
            len(tables),
        )
        return contexts, cuts

    exact, expected = jobs(n)
    contexts, cuts = jobs(layout.size)
    mask_direct(torch.from_numpy(contexts), torch.from_numpy(direct[order]))
    np.testing.assert_array_equal(contexts[:n], exact)
    np.testing.assert_array_equal(cuts[: starts[n]], expected[: starts[n]])
    assert np.all(contexts[n:, 1] == contexts[n:, 2])
