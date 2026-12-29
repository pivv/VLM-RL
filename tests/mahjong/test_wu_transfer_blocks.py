"""Exercise the worker/learner protocol even on machines without CUDA."""

from concurrent.futures import ThreadPoolExecutor
from multiprocessing.connection import Pipe

import pytest
import torch

from vlm_rl.envs.mahjong import wu_rollin
from vlm_rl.envs.mahjong import wu_rollout as w
from vlm_rl.rollout import PolicyStep, Rollout

from .test_riichi_kan import READY, deal
from .test_t_inputs import policy


def test_transfer_across_packet_and_block_boundaries():
    blocks = w.TransferBlocks(5)
    expected = torch.arange(23, dtype=torch.int32)
    for p in expected.split([3, 2, 12, 0, 6]):
        blocks.append(p)
    assert blocks.nbytes == expected.nbytes
    assert len(blocks.parts) == 5
    result = blocks.owned(expected.device)
    blocks.parts[0].zero_()
    assert torch.equal(result, expected)
    blocks.parts.pop()
    with pytest.raises(ValueError, match="incomplete"):
        blocks.owned(expected.device)


@pytest.mark.parametrize("rollin", [False, True])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_block_handoff_preserves_all_inputs(rollin, device, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    model = policy("WU").to(device)
    a, b = [model.encode(deal(READY, [n]).observation) for n in (33, 32)]
    path = Rollout(
        tuple(PolicyStep(o, 0, 0.0, -1.0, 0.0) for o in (b, a)), 0.0, True, False
    )
    inputs = model._inputs([a, b])

    def capture(ipc):
        c = w.Capture(ipc=ipc)
        if ipc:
            c.blocks = w.TransferBlocks(4093)
        c.append([a, b], inputs, [0, 1])
        c.rewards = torch.tensor([5.0, 4.0], device=device, dtype=torch.float64)
        if rollin:
            archive = c.rollin = wu_rollin.Archive(ipc=ipc)
            if ipc:
                archive.capture.blocks = w.TransferBlocks(4093)
            for i in [1, 0]:
                start = archive.save(inputs, torch.tensor([i], device=device))
                archive.results.append((start, torch.full((1, 3), i, device=device)))
            archive.results.reverse()
        return c.finish([path])

    reference = capture(False)
    producing = capture(True)
    assert producing.data.nbytes == reference.data.nbytes
    if rollin:
        assert producing.rollin.data.nbytes == reference.rollin.data.nbytes
    copied = w.TransferBlocks.owned
    order = []

    def check_release(blocks, device):
        if order:
            assert not producing.data.parts
        order.append(blocks.nbytes)
        return copied(blocks, device)

    monkeypatch.setattr(w.TransferBlocks, "owned", check_release)
    first, second = Pipe()
    with ThreadPoolExecutor(max_workers=1) as workers, first, second:
        offered = workers.submit(w.offer, first, "run", 0, producing)
        actual = w.accept(second, "run", 0, 10)
        offered.result(timeout=10)
    assert len(order) == 1 + rollin
    assert torch.equal(actual.data, reference.data)
    assert torch.equal(actual.rewards, reference.rewards)
    for expected, found in zip(
        model._inputs([b, a]),
        model._inputs([w.Row(actual, i) for i in range(2)]),
        strict=True,
    ):
        assert torch.equal(expected, found)
    if rollin:
        assert torch.equal(actual.rollin.data, reference.rollin.data)
        assert torch.equal(actual.rollin.frozen, reference.rollin.frozen)
        assert (actual.rollin.rows == reference.rollin.rows).all()
