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


@torch.inference_mode()
def test_deferred_preview_routes_every_cut_and_preserves_payments(monkeypatch):
    from types import SimpleNamespace

    from vlm_rl.envs.mahjong import wu_rollout

    model = policy("WU").eval()
    monkeypatch.setenv("WU_DEVICE_PREVIEWS", "1")
    checked = set()

    def preview(rows):
        selections = []
        for i, row in enumerate(rows):
            c = row.choices
            plain = np.flatnonzero((c[:, 0] == 1) & (c[:, 1] != 1))
            reach = np.flatnonzero((c[:, 0] == 1) & (c[:, 1] == 1))
            cut = plain[turn % len(plain)]
            selected = reach[turn % len(reach)] if len(reach) else 0
            checked.add((i, int(cut)))
            selections.append([cut, selected, *[i + j / 16 for j in range(12)]])
        return torch.tensor(selections, dtype=torch.float32)

    monkeypatch.setattr(model, "preview_tensor", preview)

    def forbid(*args, **kwargs):
        pytest.fail("the preview must stay on the device until the transition report")

    monkeypatch.setattr(model, "greedy_previews", forbid)
    with wt_batch.feature_backend("cpu"):
        tables = imported(list(fixtures()))[::-1]
        for turn in range(14):
            dispatch = wu_resident.Dispatch(tables)
            dispatch.link_previews = True
            batch = wt_batch.encode_batch(model, (), tables=tables, dispatch=dispatch)
            saved = dispatch.preview
            assert saved is not None
            actual = model._inputs(batch)
            cache = wu_rollout.Capture()
            saved.capture = cache
            ids = {id(o): i for i, o in enumerate(batch)}
            dispatch.timeline = SimpleNamespace(index=ids)
            cache.append(batch, actual, list(range(len(batch))))
            cache.rewards = torch.arange(len(batch))
            dispatch.receive([None, None, None, saved.selection])
            assert [ids[id(o)] for o in batch] == list(range(len(batch)))
            path = SimpleNamespace(
                steps=[SimpleNamespace(obs=o) for o in reversed(batch)]
            )
            assert cache.finish([path]).rewards.tolist() == list(
                reversed(range(len(batch)))
            )
            reference = model._inputs(list(batch), fused_upload=False)
            for j, (got, want) in enumerate(zip(actual, reference, strict=True)):
                if j in (7, 20):
                    assert not got[:, want.size(1) :].count_nonzero()
                    got = got[:, : want.size(1)]
                torch.testing.assert_close(
                    got,
                    want,
                    atol=0,
                    rtol=0,
                    msg=lambda m, turn=turn, j=j: f"cut {turn} field {j} {m}",
                )
    assert len(checked) > 14


def test_prism_compares_real_decisions_and_reports_numeric_drift(monkeypatch):
    from experiments.mahjong_wu_compat import _compare_signature

    monkeypatch.delenv("WU_STRICT_FLOATS", raising=False)
    old = {("step", 0, 1): "sample", ("branch", 0, 1): "trial"}
    scores = torch.tensor([[0.0, 1.0]])
    updated = scores + 1e-7
    summary = _compare_signature((old, scores), (old, updated), "paired")
    assert summary["changed_floats"] == 2
    for k in old:
        with pytest.raises(ValueError, match=k[0]):
            _compare_signature((old, scores), ({**old, k: "changed"}, scores), "paired")
    with pytest.raises(AssertionError, match="log_prob"):
        _compare_signature((old, scores), (old, scores + 0.01), "paired")
    monkeypatch.setenv("WU_STRICT_FLOATS", "1")
    with pytest.raises(AssertionError, match="log_prob"):
        _compare_signature((old, scores), (old, updated), "paired")


@wt_batch.feature_backend("cpu")
def test_scheduled_layouts_skip_inactive_and_refresh_only_dealt_lanes():
    from vlm_rl.envs.mahjong.wu_jobs import Layout, Scheduled

    tables = imported(list(fixtures()))
    pool = tables[0].pool
    slots = torch.tensor([t.slot for t in tables])
    walls = torch.tensor([pool.walls.slot[t._state.game] for t in tables])
    group = torch.arange(len(tables)) % 2
    group[-1] = 2
    deal = torch.arange(len(tables)) == 1
    plan = Scheduled(pool, slots, walls, group, 2, deal)
    assert not plan.sizes[[1, -1]].any()
    original = plan.sizes.clone()
    jobs = torch.tensor([[slots[1] ^ 1, slots[1], walls[1], -1]], dtype=torch.int32)
    plan.receive(plan.redeal(torch.tensor([1]), jobs))
    assert torch.equal(plan.sizes[~deal], original[~deal])
    for k in range(2):
        ids = torch.where(group == k)[0].flip(0)
        subset = [tables[i] for i in ids]
        got = Layout(subset, "cpu", *plan.take(k, ids))
        expected = Layout(subset, "cpu")
        for field in ("rows", "view_specs", "form_specs", "meta", "positions"):
            np.testing.assert_array_equal(getattr(got, field), getattr(expected, field))


def test_prediction_reservoir_uses_hidden_labels_only_to_nominate(monkeypatch):
    """Identical public choices with an inverted risk rank, a control and no slot."""
    from random import Random
    from types import SimpleNamespace

    from experiments.mahjong_wu_special import NAMES, Specialty
    from play.mahjong.table import Table

    for key in ("WU_NATIVE_PRISM", "WU_SPECIAL_PRISM", "WU_PREDICTION_PRISM"):
        monkeypatch.setenv(key, "1")
    monkeypatch.setenv("WU_PREDICTION_PRISM_RATE", "0.5")
    seeds = (1227, 1239, 1226)
    n = len(seeds)
    with wt_batch.feature_backend("cpu"):
        tables = imported([Table((), 710, 169) for _ in seeds])
        pool = tables[0].pool
        pool.states[::2, 38] = 17
        flow = SimpleNamespace(
            keys=[(seed, 0) for seed in seeds],
            slots=torch.arange(n) * 2,
            edges=torch.arange(n),
        )
        defense = {seed: SimpleNamespace(rng=Random(seed)) for seed in seeds}
        sample = Specialty(
            SimpleNamespace(pool=pool, budget=2),
            flow,
            defense,
            {},
            {},
            {},
            False,
            {},
            (),
        )
        specs = np.zeros((n, 21), np.int32)
        specs[:, 0] = flow.slots.numpy()
        choices = np.zeros((n, len(tables[0].choices), 11), np.int64)
        for i, c in enumerate(tables[0].choices):
            if c.kind == "discard":
                choices[:, i, 0] = 1
                choices[:, i, 2] = tables[0].observation.hand.index(c.tiles[0]) + 1
        a = next(i for i, c in enumerate(tables[0].choices) if c.kind == "discard")
        pos = choices[0, a, 2] - 1
        truth = np.zeros((n, 926), np.int16)
        truth[:, 0] = truth[:, 35 + pos] = 1
        risk = np.full((n, 14), 0.1, np.float32)
        risk[:, pos] = [0.01, 0.2, 0.01]
        predictions = np.full((n, 80), 0.5, np.float32)
        predictions[:, 3:17] = 0.2
        sample.step(
            specs,
            np.full((n, 32), -1, np.int32),
            np.zeros((n, 8), np.int32),
            choices,
            np.zeros((n, 1, 232), np.int64),
            np.zeros((n, 14, 6), np.float32),
            truth,
            np.full((n, 2), a, np.int64),
            predictions,
            risk=risk,
            actions=np.full(n, a, np.int64),
        )
        _, report = sample.close(flow, None, [], tables)
        assert report[:, 105].tolist() == [1, 1, 0]
        assert report[:, 99].tolist() == [17, 17, 0]
        assert [NAMES[k] for k in report[:2, 100]] == [
            "prediction_ron_low",
            "control_ron_low",
        ]
        assert report[0, 101:103].tolist() == report[1, 101:103].tolist()


def test_guard_slot_stratifies_public_comparison_without_prediction_lottery():
    from collections import Counter
    from random import Random
    from types import SimpleNamespace

    from experiments.mahjong_wu_special import GUARDS, Specialty
    from play.mahjong.table import Table

    n = 8
    with wt_batch.feature_backend("cpu"):
        tables = imported([Table((), 710, 169) for _ in range(n)])
        pool = tables[0].pool
        slots = torch.arange(n) * 2
        pool.states[::2, 38] = 17
        pool.states[::2, 0] = 7
        # Simulate a first rival already in riichi on six lanes.
        pool.states[:12:2, 40 + 28 * ((tables[0].turn + 1) % 4) + 17] |= 4
        flow = SimpleNamespace(
            keys=[(i, 0) for i in range(n)], slots=slots, edges=torch.arange(n)
        )
        sample = Specialty(
            SimpleNamespace(pool=pool, budget=2),
            flow,
            {i: SimpleNamespace(rng=Random(i)) for i in range(n)},
            {},
            {},
            {},
            True,
            None,
            (),
            prediction=False,
            coverage=True,
        )
        specs = np.zeros((n, 21), np.int32)
        specs[:, 0] = slots.numpy()
        choices = np.zeros((n, len(tables[0].choices), 11), np.int64)
        seen = set()
        indices = []
        for i, c in enumerate(tables[0].choices):
            if c.kind == "discard" and c.tiles[0] // 4 not in seen:
                seen.add(c.tiles[0] // 4)
                indices.append(i)
                choices[:, i, 0] = 1
                choices[:, i, 2] = tables[0].observation.hand.index(c.tiles[0]) + 1
            if len(indices) == 2:
                break
        a, b = indices
        p, q = choices[0, indices, 2] - 1
        shape = np.zeros((n, 14, 6), np.float32)
        shape[:, q, 0] = 1
        shape[1, p, 0] = 2 / 3
        labels = np.zeros((n, 926), np.int16)
        labels[:, 0] = labels[:, 1] = labels[:, 35 + p] = 1
        labels[:, 49 + p] = 80
        labels[1, 49 + p] = 20
        labels[1, 2] = 1
        labels[2, 101 + tables[0].choices[b].tiles[0] // 4] = 3
        labels[3, 35 + p] = 0  # push passes
        labels[4, 35 + q] = 1  # neither passes
        labels[5, 35 + q] = -1  # cannot label unknown as safe
        labels[7, 35 + p] = 0
        labels[7, 35 + q] = 1  # inversion
        labels[7, 49 + q] = 80
        pred = np.full((n, 80), 0.5, np.float32)
        pred[1, 17 + p] = 9000
        risk = np.full((n, 14), 0.2, np.float32)
        risk[:, q] = 0.01
        yaku = np.zeros((n, 3, 14), np.int16)
        yaku[:, 0, p] = 1 << 5
        review = np.zeros((n, 32), np.int32)
        review[:, 6:13] = -1
        keep = sample.step(
            specs,
            review,
            np.zeros((n, 8), np.int32),
            choices,
            np.zeros((n, 1, 232), np.int64),
            shape,
            labels,
            np.full((n, 2), a, np.int64),
            pred,
            yaku,
            risk=risk,
            actions=np.full(n, a, np.int64),
        )
        _, report = sample.close(flow, None, [], tables)
        assert report[:, 107].tolist() == [17, 17, 17, 17, 0, 0, 17, 17]
        assert not report[:, 99].any()
        tags = lambda i: {
            k for j, k in enumerate(GUARDS) if int(report[i, 113]) & (1 << j)
        }
        assert {
            "no_safe_near",
            "high",
            "price_miss",
            "south4",
            "single_wait",
            "flush",
        } <= tags(0)
        assert {"no_safe_far", "low", "multi_wait", "price_miss"} <= tags(1)
        assert "confirmed" in tags(2) and tags(3) == {"clean_push"}
        assert "silent" in tags(6) and "inversion" in tags(7)
        for i in (0, 1, 2, 3, 6, 7):
            assert keep[i] and list(report[i, 109:111]) == [a, b]
            sample.references[i][17] = (1220, tables[i])
            sample.bind(i, SimpleNamespace(saved=[], finals=[]), report[i], Counter())
            assert set(sample.guards[i].guard_tags) == tags(i)


def test_wait_switch_uses_live_distinct_ron_waits_and_keeps_declaration():
    from collections import Counter
    from random import Random
    from types import SimpleNamespace

    from experiments.mahjong_decision_drills import decision_table
    from experiments.mahjong_wu_special import Specialty
    from vlm_rl.envs.mahjong import yaku_distance as yd

    with wt_batch.feature_backend("cpu"):
        tables = imported([decision_table(8200, 169, "wait_drill", 8200)[0]])
        t = tables[0]
        pool = t.pool
        obs = wt_batch.encode_batch(
            policy("WU").eval(), [t.observation], tables=tables
        )[0]
        flow = SimpleNamespace(
            keys=[(8200, 0)],
            slots=torch.zeros(1, dtype=torch.long),
            edges=torch.arange(1),
        )
        # Riichi discards 9 and 17 leave different three-copy waits at 2000
        # points, whereas the other riichi options change width or value.
        a, b = 9, 17
        assert t.choices[a].kind == t.choices[b].kind == "riichi"
        original = obs.outcomes.astype(np.int64)
        ron = original[:, yd.MODE] == yd.RON
        first = ron & (original[:, yd.PARENT] == a + 1)
        second = ron & (original[:, yd.PARENT] == b + 1)
        assert first.sum() == second.sum() == 1

        def sample(rows, *, enabled=True, rounds=2):
            bank = Specialty(
                SimpleNamespace(pool=pool, budget=2),
                flow,
                {},
                {8200: SimpleNamespace(rng=Random(13))},
                {},
                {},
                True,
                None,
                (),
                compare_waits=enabled,
            )
            for step in range(rounds):
                pool.states[0, 38] = 17 + step
                bank.references[8200][17 + step] = (17 + step, t)
                bank.step(
                    np.zeros((1, 21), np.int32),
                    np.zeros((1, 32), np.int32),
                    np.zeros((1, 8), np.int32),
                    obs.choices[None].astype(np.int64),
                    rows[None],
                    obs.shape[None].astype(np.float32),
                    None,
                    None,
                    risk=None,
                    actions=np.array([a], np.int64),
                )
                if step + 1 < rounds:
                    bank.close(flow, None, tables, [])
            _, report = bank.close(flow, None, [], tables)
            counts = Counter()
            groups = bank.bind(
                8200, SimpleNamespace(saved=[], finals=[]), report[0], counts
            )
            return bank.waits.get(8200), groups[3][0], counts

        wait, decl, counts = sample(original)
        assert wait.kind == "wait_switch" and wait.actions == (a, b)
        assert decl.obs_id != wait.obs_id and decl.kind == "tactics_riichi"
        assert (
            counts["wait_switch.equal_both"] == 1 and counts["wait_switch.turns"] == 2
        )
        assert sample(original, rounds=1)[0] is None  # declaration reserved this turn
        assert sample(original, enabled=False)[0] is None
        rows = original.copy()
        # Only the other declaration mode and tsumo quotes remain live.
        rows[ron & ~first & (rows[:, yd.PARENT] != 19), yd.UNSEEN] = 0
        assert sample(rows)[2]["wait_switch.turns"] == 0
        # Red and ordinary fives have the same wait face.
        rows[second, yd.UNSEEN] = 1
        rows[first, yd.WAIT] = 5
        rows[second, yd.WAIT] = 39
        assert sample(rows)[2]["wait_switch.turns"] == 0
