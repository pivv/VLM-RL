import pytest
import torch

from experiments import mahjong_wu_graph as graph
from experiments.mahjong_wu_graph_probe import capture, fixture, flags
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

    class SimulatedSlot(graph.Slot):
        def __init__(self, model, batch, vis, shape, flags):
            self.shape = shape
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
        return
    # A bad padded Q must never be returned, timed, or used by the learner.
    cache = graph.Graphs()
    cache.hits = 1
    assert graph.bucket(batch) == (32, *graph.layout(batch)[1:])
    with graph.latency.collect() as timer:
        timer.start("normal")
        torch.testing.assert_close(cache.infer(model, batch, kw), model(batch))
        assert timer.native["graph_padding_rejections"] == 1
        assert timer.native["eager_calls"] == 1 and timer.native["eager_rows"] == 3
        assert not timer.native["graph_calls"]
    assert not cache.slots and len(cache.padding_errors) == 1
    cache = capture(model, batch, kw, "normal")
    assert len(cache.padding_errors) == 1
    assert not cache.disabled
    for shift in (0, 1):
        changed = tuple(x.roll(shift, 0) for x in batch)
        torch.testing.assert_close(cache.infer(model, changed, kw), model(changed))
    assert len(cache.slots) == 1
    assert next(iter(cache.slots.values())).shape == graph.layout(batch)
    # A new row count in the rejected bucket gets a separate exact graph.
    shorter = tuple(x[:-1] for x in batch)
    torch.testing.assert_close(cache.infer(model, shorter, kw), model(shorter))
    assert len(cache.slots) == 2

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
        assert next(iter(cache.slots.values())).shape == graph.layout(shorter)
        graph.finish_live()
        assert len(cache.slots) == 1 and len(cache.padding_errors) == 1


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
