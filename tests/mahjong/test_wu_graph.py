import pytest
import torch

from experiments import mahjong_wu_graph as graph
from experiments.mahjong_wu_graph_probe import fixture, flags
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
