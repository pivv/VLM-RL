"""WU observation, private targets and PRISM all refer to the same pre-action bank."""

import numpy as np
import pytest
import torch

from experiments.mahjong_wu_compat import check_review, fixtures
from vlm_rl.envs.mahjong import wt_batch, wu_resident, wu_table, wu_wall

from .test_t_inputs import policy
from .test_wu_tables import imported


@torch.inference_mode()
def test_private_targets_and_alternatives_before_commit():
    m = policy("WU").eval()
    with wt_batch.feature_backend("cpu", check=True):
        tables = imported(list(fixtures()))
        targets = wu_resident.Targets(check=True)
        dispatch = wu_resident.Dispatch(tables, targets, prism=True)
        batch = wt_batch.encode_batch(
            m,
            [t.observation for t in tables],
            tables=tables,
            targets=targets,
            dispatch=dispatch,
        )
        inputs = m._inputs(batch)
        gen = torch.Generator().manual_seed(87)
        ids = [np.flatnonzero(o.choices[:, 0]).tolist() for o in batch]
        # Exercise every distinct legal action, not only the actor's argmax.
        n_ready = n_rare = n_open = 0
        for k in range(max(map(len, ids))):
            actions = torch.tensor([row[k % len(row)] for row in ids])
            risk = torch.rand(len(tables), 14, generator=gen)
            dispatch.submit(actions, inputs, risk)
            for i, (t, o) in enumerate(zip(tables, batch, strict=True)):
                if k >= len(ids[i]):
                    continue
                labels = None
                if t.choices[0].kind == "discard" and len(t.choices) > 1:
                    labels = targets.discard(i, t)
                    n_ready += int(labels[:3, 0].any())
                if k == 0:
                    n_open += int(targets.opened(i, t, o) is not None)
                proposal = dispatch.review[i]
                n_rare += int(proposal[20] != 0)
                check_review(t, o, int(actions[i]), proposal, risk[i].numpy(), labels)
        assert n_ready and n_rare and n_open


def test_no_hidden_seat_or_wall_leaks_into_public_packets(monkeypatch):
    def reject(*args, **kw):
        pytest.fail("reconstructed public packet or replayed history on CPU")

    monkeypatch.setattr(wt_batch, "_requests", reject)
    from vlm_rl.envs.mahjong import wu_discard

    monkeypatch.setattr(wu_discard, "_packet", reject)
    with wt_batch.feature_backend("cpu"):
        t = wu_table.Lane(501, 169)
        wu_wall.deal([t])
        walls = wu_wall.WallPool()
        walls.reset([t])
        pool = wu_table.Engine([t], walls)
        pool.deal([t])

        def snapshot():
            cache = wt_batch.Prepared()
            obs = [t.observation]
            layout = wu_resident.Layout([t], obs, cache, "cpu")
            packet = wu_discard.Discards(
                obs, cache, layout.jobs, layout.n, resident=layout
            )
            return packet.views, packet.events, layout.rows, layout.history

        expected = snapshot()
        hidden = 40 + 28 * ((t.turn + 1) % 4)
        state = pool.states[t.slot]
        state[hidden + 1 : hidden + 14] = np.arange(13)
        state[hidden + 15 : hidden + 17] = [1234, 5678]
        walls.data[0, 70:] = np.arange(66)
        for x, y in zip(expected, snapshot(), strict=True):
            np.testing.assert_array_equal(x, y)
        with pytest.raises(ValueError, match="twice"):
            wu_resident.Dispatch([t, t])
        with pytest.raises(ValueError, match="live observation"):
            from dataclasses import replace

            wu_resident.Layout(
                [t], [replace(t.observation)], wt_batch.Prepared(), "cpu"
            )


@torch.inference_mode()
def test_ragged_device_plan_needs_no_python_public_observation(monkeypatch):
    """Check every feature, including red variants and forced continuations."""
    m = policy("WU").eval()
    with wt_batch.feature_backend("cpu"):
        tables = imported(list(fixtures()))
        # Use nontrivial slots to catch confusion between a row and a lane id.
        tables.reverse()
        monkeypatch.setenv("WU_DEVICE_JOBS", "0")
        expected = wt_batch.encode_batch(
            m, [t.observation for t in tables], tables=tables
        )
        monkeypatch.setenv("WU_DEVICE_JOBS", "1")

        def reject(*args, **kwargs):
            pytest.fail("scalar public input requested in native mode")

        monkeypatch.setattr(wu_table.Lane, "observation", property(reject))
        monkeypatch.setattr(wu_table.Lane, "seats", property(reject))
        monkeypatch.setattr(wu_resident, "Layout", reject)
        dispatch = wu_resident.Dispatch(tables)
        dispatch.routes = np.array(
            [(t.slot, t.pool.walls.slot[t._state.game]) for t in tables], np.int32
        )
        actual = wt_batch.encode_batch(
            m, (t.observation for t in tables), tables=tables, dispatch=dispatch
        )
        for i, (reference, row) in enumerate(zip(expected, actual, strict=True)):
            wt_batch.compare(reference, row, i)
