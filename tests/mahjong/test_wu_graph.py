import pytest
import torch

from experiments import mahjong_wu_graph as graph
from experiments.mahjong_wu_graph_probe import (
    _difference,
    _legacy_moments,
    capture,
    check_widths,
    fixture,
    flags,
    repeat_check,
)
from experiments.mahjong_wu_rolling import preview_routes
from experiments.mahjong_wu_schedule import branch_tick, live_tick


@pytest.fixture(scope="module")
def sample():
    with torch.no_grad():
        return fixture()


@pytest.mark.parametrize("kind", ["normal", "practice", "branch"])
@torch.no_grad()
def test_fixed_slots_match_all_heads(sample, kind):
    model, batch = sample
    assert model.plans and model.riichi_context and not model.opponent_history
    if kind == "branch":
        batch = batch[:-1]
    kw = flags(kind)
    expected = model(batch, **kw)
    vis = graph.visibility(model, batch)
    shape = graph.bucket(batch)
    static = graph.static_inputs(batch, shape)
    padded = vis.new_empty(shape[0], shape[3], vis.size(-1))
    graph.fill((*static, padded), (*batch, vis))
    result = model(static, **kw, _wu_visibility=padded)
    trimmed = graph.trim(result, len(vis), batch[2].size(1), kw)
    graph.fill(static, tuple(x[1:] for x in batch))
    torch.testing.assert_close(trimmed, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.no_grad()
def test_graph_replays_different_obs(sample, monkeypatch):
    from copy import deepcopy

    monkeypatch.setenv("WU_COLLECT_STRICT", "1")
    model, batch = sample
    model = deepcopy(model).cuda()
    batch = tuple(x.cuda() for x in batch)
    cache = graph.Graphs()
    cache.hits = 1
    for start in (0, 1, 2):
        x = tuple(t[start:] for t in batch)
        torch.testing.assert_close(
            cache.infer(model, x, flags("normal")),
            model(x, **flags("normal")),
            atol=3e-3,
            rtol=1e-2,
        )
    assert len(cache.slots) == 1


def test_compiled_routes():
    ids = torch.arange(5)
    states = torch.randint(3, (10, 270), dtype=torch.int32)
    held = ids == 1
    owner = torch.randint(2, (5, 4))
    for fn, args in [
        (
            live_tick,
            (
                states,
                ids * 2,
                ids < 3,
                held,
                owner == 0,
                ids,
                torch.tensor(1),
                owner,
                True,
                torch.tensor(3),
            ),
        ),
        (
            branch_tick,
            (states, ids * 2, ids * 0, held, owner, ids, 2, torch.tensor(13)),
        ),
        (preview_routes, (states, ids * 2, torch.arange(53), owner, ids, 2, held)),
    ]:
        torch.testing.assert_close(
            torch.compile(fn, backend="eager", dynamic=True, fullgraph=True)(*args),
            fn(*args),
        )


@pytest.mark.parametrize("bad_replay", [False, True])
def test_padding_drift_recaptures_only_verified_shapes(monkeypatch, bad_replay):
    """Simulate layout-dependent BF16 Q drift and a broken replay separately."""
    monkeypatch.setenv("WU_COLLECT_STRICT", "1")
    monkeypatch.setattr(graph.wu_fast, "mixed", lambda _: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (10 << 30, 16 << 30))
    monkeypatch.setattr(graph, "visibility", lambda m, b: b[7][..., None])

    def model(batch, **kwargs):
        x = batch[2]
        q = x[..., None].expand(-1, -1, 4).clone()
        if len(x) > 3:
            q[:, 0, 1] += 0.004523
        return x, x[:, 0], x, q

    released = []

    class Capture:
        def reset(self):
            released.append(True)

    class SimulatedSlot(graph.Slot):
        def __init__(self, model, batch, vis, shape, flags):
            self.shape = shape
            self.graph = Capture()
            self.inputs = graph.static_inputs(batch, shape)
            self.vis = vis.new_empty(shape[0], shape[3], vis.size(-1))

        def run(self, batch, vis, flags):
            graph.fill((*self.inputs, self.vis), (*batch, vis))
            result = self.reference(model, batch, flags)
            if bad_replay:
                result[-1][:, 0, 1] += 0.01
            return result

    monkeypatch.setattr(graph, "Slot", SimulatedSlot)
    kw = dict(flags("normal"), predictions=False, forecast_predictions=False)
    batch = (torch.arange(6).view(3, 2).float() / 100,) * 22
    if bad_replay:
        with pytest.raises(AssertionError, match="동일 크기 그래프 재생 불일치"):
            capture(model, batch, kw, "normal")
        assert len(released) == 1
        return
    # A bad padded Q must never be returned, timed, or used by the learner.
    cache = graph.Graphs()
    cache.hits = 1
    assert graph.bucket(batch) == (32, 2, 16, 32, 2, 16)
    with graph.latency.collect() as timer:
        timer.start("normal")
        torch.testing.assert_close(cache.infer(model, batch, kw), model(batch))
        assert timer.native["graph_padding_rejections"] == 1
        assert timer.native["graph_error_q"] == timer.native["graph_drift_rows"] == 1
        assert timer.native["eager_calls"] == 1 and timer.native["eager_rows"] == 3
        assert not timer.native["graph_calls"]
    assert not cache.slots and len(cache.padding_errors) == 1
    assert len(released) == 1
    cache = capture(model, batch, kw, "normal")
    assert len(released) == 2
    assert len(cache.padding_errors) == 1
    assert not cache.disabled
    for shift in (0, 1):
        changed = tuple(x.roll(shift, 0) for x in batch)
        torch.testing.assert_close(cache.infer(model, changed, kw), model(changed))
    assert len(cache.slots) == 1
    assert check_widths(cache, model, batch, kw) is None
    assert next(iter(cache.slots.values())).shape == graph.layout(batch)
    # A new row count in the rejected bucket gets a separate exact graph.
    shorter = tuple(x[:-1] for x in batch)
    torch.testing.assert_close(cache.infer(model, shorter, kw), model(shorter))
    assert len(cache.slots) == 2
    cache.clear()
    cache.clear()
    assert len(released) == 4

    # A full live cache must not starve the actor-only drain. Once a
    # padding mismatch is rejected, the next hot shape runs at exact size.
    monkeypatch.setenv("WU_COLLECT_GRAPH", "1")
    monkeypatch.setenv("WU_GRAPH_LIMIT", "1")
    monkeypatch.setenv("WU_GRAPH_HOT", "1")
    with graph.collection(), graph.latency.collect() as timer:
        cache = graph._current.get()
        timer.start("normal")
        for _ in range(3):
            torch.testing.assert_close(cache.infer(model, batch, kw), model(batch))
        assert timer.native["graph_calls"] == 2
        assert timer.native["graph_reuses"] == 1
        branch = dict(kw, actor_only=True)
        assert cache.infer(model, shorter, branch) is None
        graph.finish_live()
        assert not cache.slots and timer.native["graph_released"] == 1
        torch.testing.assert_close(cache.infer(model, shorter, branch), model(shorter))
        # The live Q failure has not spent the branch-only capture budget.
        assert not cache.slots and len(cache.padding_errors) == 2
        torch.testing.assert_close(cache.infer(model, shorter, branch), model(shorter))
        assert next(iter(cache.slots.values())).shape == graph.layout(shorter)
        graph.finish_live()
        assert len(cache.slots) == 1 and cache.rejected == {False: 1, True: 1}


@torch.no_grad()
def test_exact_bf16_layout_preserves_all_vrpo_heads(sample, monkeypatch):
    model, batch = sample
    monkeypatch.setattr(graph.wu_fast, "mixed", lambda _: True)
    monkeypatch.setenv("WU_FLASH", "1")
    kw = flags("normal")
    expected = model(batch, **kw)
    static = graph.static_inputs(batch, graph.layout(batch))
    graph.fill(static, batch)
    result = model(static, _wu_visibility=graph.visibility(model, batch), **kw)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.parametrize("kind", ["normal", "practice", "branch"])
@torch.no_grad()
def test_bf16_shared_widths_preserve_real_heads(sample, monkeypatch, kind):
    model, batch = sample
    if kind == "branch":
        batch = batch[:-1]
    monkeypatch.setattr(graph.wu_fast, "mixed", lambda _: True)
    monkeypatch.setenv("WU_FLASH", "1")
    kw = flags(kind)
    n, h, a, k, s, p = graph.layout(batch)
    shape = graph.bucket(batch)
    assert shape[1] == h and shape[4] == s
    assert shape[0] > n and shape[2] > a and shape[3] > k and shape[5] > p
    static = graph.static_inputs(batch, shape)
    # A second, narrower request must clear prices and plans left by the first.
    for start in (0, 3):
        x = tuple(t[start:] for t in batch)
        vis = graph.visibility(model, x)
        padded = vis.new_empty(shape[0], shape[3], vis.size(-1))
        graph.fill((*static, padded), (*x, vis))
        actual = model(static, **kw, _wu_visibility=padded)
        torch.testing.assert_close(
            graph.trim(actual, len(vis), a, kw), model(x, **kw), atol=3e-3, rtol=1e-2
        )


def test_mixed_widths_warm_up_one_slot_and_reuse(monkeypatch):
    monkeypatch.setattr(graph.wu_fast, "mixed", lambda _: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (10 << 30, 16 << 30))
    monkeypatch.setattr(graph, "visibility", lambda m, b: b[7][..., None])

    def model(batch, **kwargs):
        x = batch[2]
        return x, x[:, 0], x

    class SimulatedSlot(graph.Slot):
        def __init__(self, model, batch, vis, shape, flags):
            self.shape = shape
            self.inputs = graph.static_inputs(batch, shape)
            self.vis = vis.new_empty(shape[0], shape[3], vis.size(-1))

        def run(self, batch, vis, flags):
            graph.fill((*self.inputs, self.vis), (*batch, vis))
            return self.reference(model, batch, flags)

    monkeypatch.setattr(graph, "Slot", SimulatedSlot)
    cache = graph.Graphs()
    cache.hits = 4
    kw = flags("branch")
    prototype = (torch.ones(1, 1),) * 21
    with graph.latency.collect() as timer:
        timer.start("prism")
        for i, widths in enumerate(
            [
                (25, 92, 15, 60, 7, 15),
                (29, 92, 16, 65, 7, 16),
                (31, 92, 17, 85, 7, 17),
                (30, 92, 15, 58, 7, 15),
                (27, 92, 14, 53, 7, 14),
            ]
        ):
            batch = graph.static_inputs(prototype, widths)
            for field in batch:
                field.fill_(i)
            result = cache.infer(model, batch, kw)
            if i < 3:
                assert result is None
            else:
                torch.testing.assert_close(result, model(batch))
        assert timer.native["graph_cold"] == 3
        assert timer.native["graph_reuses"] == 1
        assert check_widths(cache, model, batch, kw) == (27, 92, 15, 54, 7, 15)
        assert timer.native["graph_reuses"] == 2
        assert timer.native["graph_captures"] == 1
        assert next(iter(cache.slots.values())).shape == (32, 92, 24, 96, 7, 24)
        for h, s in [(93, 7), (92, 8)]:
            batch = graph.static_inputs(prototype, (28, h, 14, 53, s, 14))
            assert cache.infer(model, batch, kw) is None
        assert timer.native["graph_cold"] == 5


def test_overflow_reports_axis_and_respects_original_peak_bounds():
    with graph.latency.collect() as timer:
        timer.start("practice")
        assert graph._bucket((1024, 119, 25, 218, 15, 26), True) == (
            1024,
            119,
            32,
            256,
            15,
            32,
        )
        for reason, shape in [
            ("rows", (4097, 120, 14, 150, 6, 14)),
            ("history", (1024, 161, 14, 150, 6, 14)),
            ("outcomes", (4096, 119, 14, 161, 6, 14)),
            ("mask", (2048, 119, 32, 320, 6, 14)),
            ("actions", (4096, 119, 25, 110, 6, 14)),
            ("plans", (4096, 119, 14, 110, 6, 25)),
            ("special", (4096, 119, 14, 110, 13, 14)),
        ]:
            assert graph._bucket(shape, True) is None
            assert timer.native["graph_oversize_" + reason] == 1


def test_production_replay_mismatch_is_not_marked_as_bf16_drift(monkeypatch):
    monkeypatch.setenv("WU_COLLECT_STRICT", "0")
    monkeypatch.setattr(graph.wu_fast, "mixed", lambda _: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (10 << 30, 16 << 30))
    monkeypatch.setattr(graph, "visibility", lambda m, b: b[7][..., None])

    def model(batch, **kwargs):
        x = batch[2]
        return x, x[:, 0], x

    class BrokenReplay:
        def __init__(self, *args):
            pass

        def run(self, batch, vis, flags):
            return tuple(x + 1 for x in model(batch))

        def reference(self, model, batch, flags):
            return model(batch)

    monkeypatch.setattr(graph, "Slot", BrokenReplay)
    batch = (torch.rand(3, 2),) * 21
    cache = graph.Graphs()
    cache.hits = 1
    with graph.latency.collect() as timer:
        timer.start("prism")
        torch.testing.assert_close(
            cache.infer(model, batch, flags("branch")), model(batch)
        )
        assert cache.disabled and not cache.padding_errors
        assert timer.native["graph_replay_mismatch"] == 1
        assert timer.native["graph_stable_difference"] == 1
        assert cache.infer(model, batch, flags("branch")) is None
        assert timer.native["graph_disabled_calls"] == 1
        assert timer.native["graph_error_actor"] == 1
        assert not timer.native["graph_padding_rejections"]


def test_draw_moments_match_grouped_posterior():
    from vlm_rl.envs.mahjong.draw_belief import DrawBelief

    belief = DrawBelief()
    rng = torch.Generator().manual_seed(1222)
    left = (torch.arange(34) % 5).expand(24, -1)
    w = left[..., None] - belief.held_total
    logits = 4 * torch.randn(w.shape, generator=rng)
    probabilities = logits.masked_fill(w < 0, -torch.inf).softmax(-1)
    old = _legacy_moments("cpu")(probabilities, w)
    actual = belief._moments(probabilities, w)
    torch.testing.assert_close(actual, old, rtol=1e-6, atol=1e-7)
    assert not actual[left == 0].any()
    assert not belief.state_dict()
    # The stored policy mask has -inf for illegal actions.
    same = torch.tensor([0.0, -torch.inf, 0.0])
    assert _difference(same, same)["changed"] == 0
    assert _difference(same, same + 0.01)["outside_tolerance"] == 2


@pytest.mark.parametrize(
    "eager_changes,graph_changes", [(True, False), (False, True), (True, True)]
)
def test_repeat_diagnosis_rejects_small_same_shape_drift(
    monkeypatch, eager_changes, graph_changes
):
    monkeypatch.setenv("WU_COLLECT_STRICT", "0")
    monkeypatch.setattr(graph.wu_fast, "mixed", lambda _: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (10 << 30, 16 << 30))
    monkeypatch.setattr(graph, "visibility", lambda m, b: b[7][..., None])

    def model(batch, **kwargs):
        x = batch[2]
        return x, x[:, 0], x

    class Unstable:
        def __init__(self, *args):
            self.n_eager = self.n_replay = 0

        def run(self, batch, vis, flags):
            self.n_replay += 1
            x, v, r = model(batch)
            return x + 0.001 + self.n_replay * graph_changes * 0.0001, v, r

        def reference(self, model, batch, flags):
            self.n_eager += 1
            x, v, r = model(batch)
            return x + self.n_eager * eager_changes * 0.0001, v, r

    monkeypatch.setattr(graph, "Slot", Unstable)
    batch = (torch.zeros(3, 2),) * 21
    cache = graph.Graphs()
    cache.hits = 1
    with graph.latency.collect() as timer:
        timer.start("prism")
        actual = cache.infer(model, batch, flags("branch"))
        torch.testing.assert_close(actual, model(batch), rtol=0, atol=0)
        assert cache.disabled and not cache.slots
        assert timer.native["graph_eager_unstable"] == eager_changes
        assert timer.native["graph_replay_unstable"] == graph_changes
        assert not timer.native["graph_stable_difference"]
        assert not timer.native["graph_calls"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.no_grad()
def test_graph_draw_repeatability(sample, monkeypatch):
    from copy import deepcopy

    monkeypatch.setenv("WU_FAST", "1")
    model, batch = sample
    model = deepcopy(model).cuda().requires_grad_(False)
    batch = tuple(x.cuda() for x in batch)
    report = repeat_check(model, batch, flags("normal"))
    for pair in report.values():
        assert pair["draws"]["changed"] == 0
        assert pair["actor"]["outside_tolerance"] == 0


@pytest.mark.parametrize("gc_enabled", [True, False])
def test_capture_preserves_first_exception_and_restores_gc(gc_enabled):
    import gc
    from unittest.mock import Mock

    cuda_graph = Mock()
    cuda_graph.capture_end.side_effect = RuntimeError("capture invalidated")
    original = ValueError("forward error")

    def forward(inputs):
        assert not gc.isenabled()
        raise original

    was_enabled = gc.isenabled()
    try:
        (gc.enable if gc_enabled else gc.disable)()
        with pytest.raises(ValueError, match="forward error") as info:
            graph._record(cuda_graph, forward, (), {})
        assert gc.isenabled() == gc_enabled
        cuda_graph.capture_end.assert_called_once()
        assert info.value is original
        assert "capture invalidated" in original.__notes__[0]
        with pytest.raises(RuntimeError, match="capture invalidated"):
            graph._record(cuda_graph, lambda x: x, (), {})
        assert gc.isenabled() == gc_enabled
        cuda_graph.capture_end.side_effect = None
        assert graph._record(cuda_graph, lambda x: x, 7, {}) == 7
        assert gc.isenabled() == gc_enabled
    finally:
        (gc.enable if was_enabled else gc.disable)()
