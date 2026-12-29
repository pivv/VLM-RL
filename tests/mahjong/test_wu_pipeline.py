"""Device-only supervision and CPU practice starts are disjoint from replay."""

import copy
from dataclasses import replace

import numpy as np
import pytest
import torch

from experiments import mahjong_fleet as fleet
from experiments import mahjong_ppo as ppo
from experiments import mahjong_replay_pages as pages
from experiments.mahjong_aux_replay import AuxiliaryReplay
from experiments.mahjong_curriculum import pao_table
from experiments.mahjong_wu_args import settings
from vlm_rl.envs.mahjong import wt_batch, wu_link
from vlm_rl.envs.mahjong import wu_rollout as w
from vlm_rl.rollout import PolicyStep, Rollout

from .test_natural_practice import BOUNDARIES
from .test_riichi_kan import READY, deal
from .test_t_inputs import policy
from .test_wu_scale import build, cli


def test_default_fresh_still_learns_and_old_replay_remains():
    cfg = settings(cli(), 8)
    args = build(cfg)
    assert not args.aux_replay and args.opponent_aux and args.defense_prism_from
    assert args.normal_only_predictors and args.q_weight
    assert "aux_replay" not in ppo.training_config(args)
    legacy = cfg.copy()
    legacy.pop("replay_capacity")
    legacy.pop("replay_half_life")
    assert build(settings(cli(), 8, legacy)).aux_replay == 32768
    enabled = build(settings(cli("--replay-capacity", "524288"), 8))
    assert enabled.aux_replay == 524288 and enabled.replay_half_life == 4
    assert ppo.next_practice(args, 1, []) is None
    first = ppo.next_practice(args, 2, [{"boundaries": BOUNDARIES}])
    assert first[1]["start"] != "normal"
    assert first == ppo.next_practice(args, 2, [{"boundaries": BOUNDARIES}])


def test_prism_admission_recency_and_paged_recovery(tmp_path, monkeypatch):
    monkeypatch.setattr(pages, "PAGE_SIZE", 8)
    o = policy("WU").encode(deal(READY, [33]).observation)
    ring = AuxiliaryReplay(32, 77, compact=True)
    ring.admissions = 16
    steps = tuple(PolicyStep(replace(o), 0, 0.0, 0.0, 0.0) for _ in range(100))
    sup = {("open", id(s.obs)): np.zeros((4, 3), np.int8) for s in steps}
    for s in steps[:2]:
        sup["branch", id(s.obs)] = object()
    paths = [Rollout(steps, 0.0, True, False)]
    ring.collect(paths, sup)
    assert ring.inserted == 16 and ring.prism.sum() == 2
    old = ring.state_dict(tmp_path)
    ring.collect(paths, sup)
    new = ring.state_dict(tmp_path)
    assert new["pages"][:2] == old["pages"]
    proposal, static, future = ring.sampling(False, 1)
    assert proposal.sum() == pytest.approx(1)
    assert static[ring.prism].sum() == pytest.approx(0.02)
    assert future[:16].sum() == pytest.approx(1 / 3)
    restored = AuxiliaryReplay.restore(new, tmp_path)
    ring.collect(paths, sup)
    restored.collect(paths, sup)
    assert restored.rows == ring.rows
    np.testing.assert_array_equal(restored.prism, ring.prism)
    assert len(AuxiliaryReplay.restore(old, tmp_path).rows) == 16
    next(pages.files(old, tmp_path)).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="corrupt"):
        AuxiliaryReplay.restore(old, tmp_path)


def test_prepared_and_fresh_match():
    m = policy("WU")
    seeds = [1279, 1280]
    opts = {
        "start": "tenpai",
        "game_type": 169,
        "round_rewards": True,
        "shuffle_opening": True,
        "suit_swap": True,
        "drill_block": 1279,
        "call_offset": None,
        "coverage": None,
        "single_round": True,
        "focus_only": True,
        "contexts": dict(zip(seeds, BOUNDARIES[:2], strict=True)),
    }
    with wt_batch.feature_backend("cpu"):
        data = {"policy": m, "config": {"batch_features": "cpu"}}
        fleet.prepare(data, (seeds, opts, True))
        prepared = data["prepared"][1]
        for seed in seeds:
            assert (seed, None) in prepared[0]
        other = ppo.play(m, seeds, rival=m, prepare_only=True, **opts)
        assert prepared[5:] == other[5:]
        for k, t in other[0].items():
            cached = prepared[0][k]
            assert t.observation == cached.observation
            assert t.log == cached.log
            np.testing.assert_array_equal(
                t._state.game.mahjong_tiles, cached._state.game.mahjong_tiles
            )
    assert pao_table(220264, 169, winds=False, control=True)[0].turn == 0


@pytest.mark.parametrize("rows", [1, 3])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_learner_unpack_separates_offset_fields(rows, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    # Odd row pitch, first float at byte 4. For one row the view reports
    # contiguous despite starting inside the preceding packed allocation.
    words = torch.arange(rows * 7, device=device, dtype=torch.float32).view(rows, 7)
    source = words[:, 1:5]
    assert source.data_ptr() % 16 == 4
    assert source.is_contiguous() == (rows == 1)
    out = w.decode_field(
        source.view(torch.int32), torch.float32, torch.float32, (2, 2), 4
    )
    assert (
        out.data_ptr() % 16 == 0 and out.storage_offset() == 0 and out.is_contiguous()
    )
    torch.testing.assert_close(out.flatten(1), source, rtol=0, atol=0)
    source.zero_()
    assert torch.all(out > 0)


def test_bank_repad_and_sparse_shard_labels():
    m = policy("WU")
    a = m.encode(deal(READY, [33]).observation)
    b = m.encode(deal(READY, [32]).observation)
    c = w.Capture()
    c.append([a], m._inputs([a]), [0])
    c.append([b, a], m._inputs([b, a]), [0])
    path = Rollout(
        tuple(PolicyStep(o, 0, 0.0, -1.0, 0.0) for o in (b, a)), 0.0, True, False
    )
    bank = c.finish([path])
    payload = fleet.pack(
        "test", [1], [path], {}, {("rank", id(a)): 2}, columns=True, device_rows=True
    )
    labels = {}
    rows, _ = fleet.unpack(payload, "test", [1], labels, bank=bank)
    obs = [s.obs for s in rows[0].steps]
    assert labels["rank", id(obs[1])] == 2
    for x, y in zip(m._inputs([b, a]), m._inputs(obs), strict=True):
        assert torch.equal(x, y) and x.dtype == y.dtype
        assert y.is_contiguous() and y.storage_offset() == 0
    with pytest.raises(ValueError, match="codec"):
        fleet.unpack(payload, "test", [1], {})


def test_prism_review_reads_only_sampled_rollout_inputs(monkeypatch):
    from experiments.mahjong_wu_diagnostics import ReviewBatch, review_sample

    model = policy("WU")
    obs = [model.encode(deal(READY, [i % 2 + 32]).observation) for i in range(23)]
    capture = w.Capture()
    capture.append(obs, model._inputs(obs), list(range(len(obs))))
    path = Rollout(
        tuple(PolicyStep(o, 0, 0.0, -1.0, 0.0) for o in obs), 0.0, True, False
    )
    bank = capture.finish([path])
    immediate, delayed = [], []
    for start in range(0, len(obs), 7):
        batch = [w.Row(bank, i) for i in range(start, min(start + 7, len(obs)))]
        inputs = model._inputs(batch)
        probs = torch.rand(inputs[2].shape[:2])
        q = torch.randn(*probs.shape, 4)
        immediate.append(ReviewBatch(inputs, probs, q))
        delayed.append(ReviewBatch(inputs, probs, q, observations=batch))
        assert not hasattr(delayed[-1], "context")
        q.zero_()
        probs.zero_()
    records = [
        {"q_top": 0, "review": i % 3 == 0, "q_disagrees": i % 3 == 1}
        for i in range(len(obs))
    ]
    calls = []
    gather = w.gather

    def counted(rows, device):
        calls.append(len(rows))
        return gather(rows, device)

    monkeypatch.setattr(w, "gather", counted)
    expected = review_sample(copy.deepcopy(records), 70, immediate)
    assert review_sample(records, 70, delayed) == expected
    assert calls == [12]


def test_native_training_rows_and_grads(monkeypatch):
    m = policy("WU")
    sup = {}
    c = w.Capture(check=True)
    with wt_batch.feature_backend("cpu"):
        paths, _ = ppo.play(
            m,
            [1279],
            game_type=169,
            supervision=sup,
            rollout_cache=c,
            round_rewards=True,
            window=256,
            compact=True,
            async_review=True,
        )
    bank = c.finish(paths)
    wu_link.validate(bank.truth, paths, sup)
    data = fleet.pack(
        "test", [1279], paths, {}, sup, columns=True, device_rows=True, linked=True
    )
    new = {}
    loaded, _ = fleet.unpack(data, "test", [1279], new, bank=bank)
    assert not new

    def fit(model, rows, labels, size):
        torch.manual_seed(44)
        sample = [replace(p, steps=p.steps[:6]) for p in rows]
        return ppo.minibatch_update(
            model,
            torch.optim.Adam(model.parameters(), lr=0.0001),
            sample,
            1,
            size,
            0.95,
            supervision=labels,
            aux_weight=0.1,
            call_weight=0.1,
            q_weight=0.1,
        )

    # Compare gradients bit for bit with identical padding. The device plan
    # pads to update-wide maxima, the legacy reader to minibatch maxima.
    for use_plan, size in (("0", 64), ("1", 128)):
        monkeypatch.setenv("WU_DEVICE_MINIBATCH", use_plan)
        ref, actual = copy.deepcopy(m), copy.deepcopy(m)
        expected = fit(ref, paths, sup, size)
        measured = fit(actual, loaded, new, size)
        # Only the packed bank carries the tensor used by the diagnostic sampler.
        diagnostics = measured.pop("predictor_metrics")
        assert diagnostics["tenpai"]["n"] > 0
        defense = diagnostics["vs_riichi"]
        assert defense["choice"] == defense["safe"] + defense["unconfirmed"]
        assert expected == measured
        for x, y in zip(ref.parameters(), actual.parameters(), strict=True):
            torch.testing.assert_close(x, y, rtol=0, atol=0)


def test_decline_ankan_then_discard_draw(monkeypatch):
    from vlm_rl.envs.mahjong.call_preview import RISK_WIDTH, requests

    obs = deal([1, 2, 3, 4, 7, 9, 11, 19, 23, 31, 31, 31, 31], [21]).observation
    assert [c.kind for c in obs.choices] == ["pass", "ankan"]
    post = dict(requests(obs))[0]
    choice = next(i for i, c in enumerate(post.choices) if c.tiles == (obs.hand[-1],))
    m = policy("WU")
    monkeypatch.setattr(
        m, "greedy_previews", lambda rows: [(choice, 0, [0.0] * (RISK_WIDTH - 1))]
    )
    with wt_batch.feature_backend("cpu", True):
        (row,) = wt_batch.encode_batch(m, [obs])
    np.testing.assert_array_equal(
        row.draw_faces, m.encode(post, followups={}).draw_faces
    )


def test_parallel_practice_preserves_seed_order_and_catalogue(monkeypatch):
    from experiments import mahjong_wu_practice as prep
    from vlm_rl.envs.mahjong import wu_table

    monkeypatch.setenv("WU_PREP_CPUS", "2")
    assert prep.cpu_count(8) == 2
    monkeypatch.setenv("WU_PREP_CPUS", "0")
    with pytest.raises(ValueError, match="WU_PREP_CPUS"):
        prep.cpu_count(8)
    m = policy("WU")
    first = 220224
    seeds = list(range(first, first + 32 * 8, 8))
    opts = {
        "start": "yaku",
        "game_type": 169,
        "round_rewards": True,
        "suit_swap": True,
        "drill_block": first,
        "focus_only": True,
        "single_round": True,
        "shuffle_opening": True,
        "contexts": {s: BOUNDARIES[s % 3] for s in seeds[:20]},
        "coverage": (seeds[20], 0, 1222),
    }
    data = {"policy": m, "config": {"batch_features": "cpu"}}
    request = (seeds, opts, True)
    fleet.prepare(data, request)
    serial = data["prepared"][1]
    with prep.executor(2) as pool:
        data.update(practice_pool=pool, practice_cpus=2)
        fleet.prepare(data, request)
    prepared = data["prepared"][1]
    assert list(serial[0]) == list(prepared[0])
    assert serial[3:] == prepared[3:]
    for key, original in serial[0].items():
        expected = wu_table.Lane.from_table(original)
        got = prepared[0][key]
        assert expected.observation == got.observation
        assert expected.log == got.log
        np.testing.assert_array_equal(expected._snap, got._snap)
        np.testing.assert_array_equal(
            expected._state.game.mahjong_tiles, got._state.game.mahjong_tiles
        )


def test_paired_pipeline_two_live_waves_and_short_tail():
    from experiments.mahjong_counterfactual import PairedPipeline

    events = []

    def run(roots):
        events.append(("start", roots))
        yield len(roots) * 4
        events.append(("done", roots))

    paired = PairedPipeline(4, run)
    paired.publish(([1], [], []))
    assert paired.advance() is None
    paired.publish(([2, 3], [], [4, 5]))
    assert paired.advance() == paired.advance() == 8
    assert events == [("start", [1, 2]), ("start", [3, 4])]
    assert paired.pending_steps == 16
    assert paired.live_steps == 16
    while paired.advance(drain=True) is not None:
        pass
    assert paired.pending_steps == 0 and paired.completed == 5
    assert [row for key, group in events if key == "done" for row in group] == list(
        range(1, 6)
    )


def test_parallel_broadcast_alignment_keeps_tied_weights_and_gradients(monkeypatch):
    from importlib import import_module

    from vlm_rl.envs.mahjong.wu_minibatch import LocalParallel

    # Use the real DataParallel replication logic, substituting only the
    # device transfer with a dense CPU allocation for each broadcast.
    def broadcast(tensors, devices, detach=False):
        if not tensors:
            return [[] for _ in devices]
        sizes = [t.numel() for t in tensors]
        flat = torch.cat([t.flatten() for t in tensors])
        views = [x.view_as(t) for x, t in zip(flat.split(sizes), tensors, strict=True)]
        return [list(tensors), views]

    monkeypatch.setattr(
        import_module("torch.nn.parallel.replicate"),
        "_broadcast_coalesced_reshape",
        broadcast,
    )
    model = torch.nn.Sequential(torch.nn.Linear(4, 1), torch.nn.Linear(1, 4))
    model.register_buffer("scalar", torch.ones(1))
    model.register_buffer("scale", torch.ones(4))
    model[1].register_parameter("alias", model[1].weight)
    parallel = LocalParallel.__new__(LocalParallel)
    torch.nn.Module.__init__(parallel)
    left, right = parallel.replicate(model, [0, 1])
    assert parallel.realigned[0] == 0 and parallel.realigned[1] > 0
    assert right[1].weight is right[1].alias is right[1]._former_parameters["weight"]
    assert right[1].weight.data_ptr() % 16 == right.scale.data_ptr() % 16 == 0
    x = torch.randn(2, 4)
    expected = model(x)
    got = left(x) + right(x)
    torch.testing.assert_close(got, 2 * expected)
    params = tuple(model.parameters())
    for a, b in zip(
        torch.autograd.grad(got.sum(), params),
        torch.autograd.grad(2 * expected.sum(), params),
        strict=True,
    ):
        torch.testing.assert_close(a, b)

    # Accumulate disjoint microbatches on the two leaf replicas, then
    # backpropagate through the saved broadcast graph exactly once.
    parallel.module = model
    parallel.device_ids = [0, 1]
    for _ in range(2):
        model.zero_grad(set_to_none=True)
        acc = parallel.accumulation()
        a, b = acc.replicas
        assert b[1].weight is b[1].alias and b[1].weight.is_leaf
        for data in (x, x * 2, x + 1):
            (a(data[:1]).sum() + b(data[1:]).sum()).backward()
        assert all(p.grad is None for p in params)
        acc.reduce()
        expected_grads = torch.autograd.grad(
            sum(model(data).sum() for data in (x, x * 2, x + 1)), params
        )
        for param, expected_grad in zip(params, expected_grads, strict=True):
            torch.testing.assert_close(param.grad, expected_grad)
            with torch.no_grad():
                param.sub_(param.grad * 0.01)


def test_device_batches_preserve_shuffled_inputs_labels_reviews_and_tail(monkeypatch):
    from experiments.mahjong_wu_compat import fixtures
    from vlm_rl.envs.mahjong.wu_minibatch import (
        DeviceBatches,
        LocalInputs,
        LocalParallel,
    )

    m = policy("WU")
    instances = iter(fixtures())
    steps = []
    reviews = {}
    for count in (1, 3, 7):
        obs = [m.encode(next(instances).observation) for _ in range(count)]
        capture = w.Capture()
        for o in obs:
            capture.append([o], m._inputs([o]), [0])
        path = Rollout(
            tuple(PolicyStep(o, 0, 0.0, -1.0, 0.0) for o in reversed(obs)),
            0.0,
            True,
            False,
        )
        bank = capture.finish([path])
        bank.truth = torch.arange(
            len(steps), len(steps) + count, dtype=torch.int16
        ).reshape(count, 1)
        for i, step in enumerate(path.steps):
            row = w.Row(bank, i)
            if i % 2 == 0:
                reviews["review", id(row)] = [(1, 2)]
            steps.append(replace(step, obs=row))
    steps = steps[::2] + steps[1::2]
    batch = [s.obs for s in steps]
    expected = w.gather(batch, "cpu")
    truth = w.targets(batch, "cpu")
    review = torch.tensor([o.index % 2 == 0 for o in batch])
    plan = DeviceBatches(steps, "cpu", labels=True, reviews=reviews)
    with monkeypatch.context() as patch:
        patch.setattr(
            torch.Tensor, "tolist", lambda self: pytest.fail("downloaded indices")
        )
        state = torch.get_rng_state()
        chunks = list(plan.epoch(6, 2))
    assert [(len(ix), n, first, last) for ix, n, first, last, *_ in chunks] == [
        (2, 6, True, False),
        (2, 6, False, False),
        (2, 6, False, True),
        (2, 5, True, False),
        (2, 5, False, False),
        (1, 5, False, True),
    ]
    ids = torch.cat([x[0] for x in chunks])
    assert torch.equal(ids.sort().values, torch.arange(len(batch)))
    torch.set_rng_state(state)
    assert torch.equal(ids, torch.cat([x[0] for x in plan.epoch(6, 2)]))
    for ix, _, _, _, inputs, linked in chunks:
        assert torch.equal(truth[ix], linked)
        assert torch.equal(plan.reviews[ix, 1, 2], review[ix])
        for got, ref in zip(inputs, expected, strict=True):
            assert got.is_contiguous() and got.storage_offset() == 0
            torch.testing.assert_close(got, ref[ix], atol=0, rtol=0)
    practice = DeviceBatches(steps, "cpu", labels=False)
    assert all(t is None for *_, t in practice.epoch(1, 0))

    # Model the multi-device scatter with unequal numbers of local actions.
    # The per-branch comparison and Q margins must use the same observation.
    chosen = steps[3].obs
    pair, n_pairs = ppo.cf.comparison_bank(
        steps,
        {("branch", id(chosen)): ppo.cf.Comparison(0, 1, 1250, q_target_gap=925)},
        "cpu",
    )
    assert n_pairs == 1
    plan.replica_devices = (torch.device("cpu"),) * 3
    ix, _, _, _, inputs, linked = next(plan.epoch(len(steps), 0))
    assert isinstance(inputs, LocalInputs) and plan.local_rows == len(steps)
    assert torch.equal(linked, truth[ix])
    chunks, flags = LocalParallel.scatter(
        None, (inputs,), {"predictions": True}, [None] * 3
    )
    assert all(f == {"predictions": True} for f in flags)
    assert all(
        t.is_contiguous() and t.storage_offset() == 0 for shard in inputs for t in shard
    )
    for i, ref in enumerate(expected):
        torch.testing.assert_close(
            torch.cat([x[0][i] for x in chunks]), ref[ix], atol=0, rtol=0
        )
    assert pair[ix, 4].bool().equal(ix == 3)
    assert pair[ix, 2:4][ix == 3].tolist() == [[1250, 925]]
    assert all(not isinstance(x, LocalInputs) for _, _, _, _, x, _ in plan.epoch(1, 0))


def test_prism_refills_only_after_a_whole_wave_fits():
    from experiments.mahjong_counterfactual import PairedPipeline
    from experiments.mahjong_wu_joint import Pending

    starts = []
    finished = []

    def run(roots):
        starts.append(roots)
        yield 8
        # Four still running, one of which is preparing its next discard.
        yield Pending(3, [], live=4)
        yield 3
        yield 1
        finished.extend(roots)

    paired = PairedPipeline(4, run, repeats=2, refill=True)
    paired.publish((range(8),))
    assert paired.advance() == paired.advance() == 8
    assert paired.running == paired.peak == 16
    assert paired.advance() == 3
    assert paired.running == 12
    paired.flush()
    assert paired.advance() == 3
    paired.flush()
    assert paired.running == 8 and paired.launched == 4
    assert paired.advance() == 1
    assert paired.refills == 1 and paired.launched == 6
    assert not finished
    for _ in range(100):
        result = paired.advance(drain=True)
        if result is None:
            break
        paired.flush()
        assert paired.running <= paired.budget
    assert paired.running == paired.pending_steps == 0
    assert paired.completed == 8 and sorted(finished) == list(range(8))
    assert starts == [[0, 1], [2, 3], [4, 5], [6, 7]]
