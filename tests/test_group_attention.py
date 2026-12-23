import torch

from vlm_rl.group_attention import GroupReadout


def test_group_readout_variable_objects_actions_and_empty_rows():
    # Two overlapping regions over patch features. Two actions refer to one region.
    torch.manual_seed(42)
    block = GroupReadout(width=8, heads=2).eval()
    with torch.no_grad():
        block.actor.weight.copy_(torch.eye(8))
        block.critic.weight.normal_()
    state = torch.randn(3, 8)
    items = torch.randn(3, 4, 8)
    queries = torch.randn(3, 2, 8)
    members = torch.tensor(
        [
            [[1, 1, 0, 0], [0, 1, 1, 0]],
            [[0, 0, 1, 1], [0, 0, 0, 0]],
            [[0, 0, 0, 0], [0, 0, 0, 0]],
        ]
    )
    actions = torch.tensor([[2, 0, 1, 2], [0, 1, 1, 0], [0, 0, 0, 0]])
    a, v = block(state, items, queries, members, actions)
    assert a.shape == (3, 4, 8) and v.shape == (3, 1)
    torch.testing.assert_close(a[0, 0], a[0, 3])
    assert a[actions == 0].count_nonzero() == 0
    assert v[2].item() == 0
    for i, g in enumerate([2, 1, 0]):
        out = block(
            state[i : i + 1],
            items[i : i + 1],
            queries[i : i + 1, :g],
            members[i : i + 1, :g],
            actions[i : i + 1],
        )
        torch.testing.assert_close(out, (a[i : i + 1], v[i : i + 1]))
    # Reordering proposals only changes their indices, not scores or summary.
    swap = actions.clone()
    swap[0] = torch.tensor([1, 0, 2, 1])
    out = block(
        state[:1], items[:1], queries[:1].flip(1), members[:1].flip(1), swap[:1]
    )
    torch.testing.assert_close(out, (a[:1], v[:1]))
    (a.mean() + v.mean()).backward()
    assert all(p.grad.isfinite().all() for p in block.parameters())
