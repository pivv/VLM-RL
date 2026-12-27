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
