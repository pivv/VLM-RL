"""The forecast may query the board, but must never add new legal actions."""

from contextlib import ExitStack

import pytest
import torch

from experiments import mahjong_ppo, mahjong_recipe
from experiments.mahjong_mixed import policy_from_config
from experiments.mahjong_observer_data import wk_config
from experiments.mahjong_table_read import include_seats
from vlm_rl.envs.mahjong.table_context import HAND_CAPACITY

from .test_full_hand import called


def settings(mode, late):
    cmd = mahjong_recipe.command(
        "public_players_forecast_critic", "train", experiment="WQ"
    )
    extra = ["--hand-late-context"] if late else []
    args = mahjong_ppo.parse_args([*cmd[4:], "--hand-table-mode", mode, *extra])[1]
    return mahjong_ppo.training_config(args)


@pytest.mark.parametrize(
    "mode,late",
    [
        ("single", False),
        ("double", False),
        ("double", True),
        ("split", True),
        ("joint", False),
        ("balanced", True),
    ],
)
def test_forecast_table_timing_and_gradient_isolation(mode, late):
    p = policy_from_config(settings(mode, late)).eval()
    x = p._inputs([called("pon").observation, called("chakan").observation])
    hand = p.hand_observer
    layers, queries = [], []
    params = [hand.status.weight, hand.seats.weight, hand.meld_kind.weight]

    def read(module, args):
        q, k, v = args
        assert k is v and k.shape[1] == 39
        queries.append(q.shape[1])

    with ExitStack() as hooks:
        for layer in hand.encoder.layers:
            hooks.enter_context(
                layer.register_forward_pre_hook(
                    lambda m, args: layers.append(args[0].shape[1])
                )
            )
        for block in (hand.table, hand.extra_read):
            if block is not None:
                hooks.enter_context(block.read.register_forward_pre_hook(read))
                params.extend([block.faces.weight, block.read.in_proj_weight])
        pred = p(x, observer_only=True)[-1]
    n = x[2].size(1)
    assert pred.logits.shape[:2] == (2, n)
    assert (
        layers
        == [HAND_CAPACITY + (0 if late else 5) + (34 if mode == "joint" else 0)] * 2
    )
    if mode == "joint":
        assert queries == []
        params.append(hand.board_input.weight)
    elif mode == "split":
        assert queries == [HAND_CAPACITY, n]
    elif mode == "double":
        assert queries == [n, n]
    else:
        assert queries == [n]
    if mode == "balanced":
        weights = hand.table.bias.softmax(-1)
        torch.testing.assert_close(
            torch.stack([weights[0], weights[1:5].sum(), weights[5:].sum()]),
            torch.full((3,), 1 / 3),
        )
    other = [
        p.actor_table.faces.weight,
        p.critic_table.faces.weight,
        p.public_encoder.layers[0].self_attn.in_proj_weight,
    ]
    grads = torch.autograd.grad(
        pred.logits[..., 0].sum(), params + other, allow_unused=True
    )
    assert all(
        g is not None and torch.isfinite(g).all() and g.norm() > 0 for g in grads[:-3]
    )
    assert all(g is None for g in grads[-3:])
    with torch.no_grad():
        logits, v, full, q = p(x, action_values=True, forecast_predictions=True)
        torch.testing.assert_close(pred.logits, full.logits)
        assert torch.isfinite(logits[:, 0] + v + q[:, 0]).all()


@pytest.mark.parametrize("mode,late", [("joint", True), ("split", False)])
def test_inconsistent_context_is_rejected(mode, late):
    with pytest.raises(SystemExit):
        settings(mode, late)
    with pytest.raises(ValueError):
        policy_from_config(
            wk_config("WQ") | {"hand_table_mode": mode, "hand_late_context": late}
        )


def test_diagnostic_read_keeps_discard_pointers_and_padded_tiles():
    tiles = torch.rand(2, HAND_CAPACITY, 96)
    board = torch.rand(2, 39, 96)
    mask = torch.arange(HAND_CAPACITY)[None] >= torch.tensor([[14], [15]])
    (joint, memory), kw = include_seats(
        None, (tiles, board), {"tgt_key_padding_mask": mask}
    )
    assert memory is board
    torch.testing.assert_close(joint[:, :-5], tiles)
    torch.testing.assert_close(joint[:, -5:], board[:, :5])
    torch.testing.assert_close(kw["tgt_key_padding_mask"][:, :-5], mask)
    assert not kw["tgt_key_padding_mask"][:, -5:].any()


def test_joint_decision_and_forecast_last_rows_equivalent():
    def build(mode):
        return policy_from_config(
            settings(mode, False) | {"table_fusion": mode, "final_read": "unified"}
        ).eval()

    full = build("joint")
    short = build("joint_readout")
    short.load_state_dict(full.state_dict())
    obs = full._inputs([called("pon").observation, called("chakan").observation])

    def outputs(p):
        a, v, pred, q = p(obs, action_values=True, forecast_predictions=True)
        return a, v, pred.logits, q

    results = outputs(full)
    for decoder in (short.actor_decoder.decoder, short.critic_decoder):
        assert decoder.table_self is None
        assert all(
            isinstance(layer, torch.nn.TransformerEncoderLayer)
            for layer in decoder.layers
        )
    reduced = outputs(short)
    torch.testing.assert_close(results, reduced, rtol=2e-5, atol=1e-5)
    with torch.no_grad():
        torch.testing.assert_close(results, outputs(short), rtol=2e-5, atol=1e-5)
        torch.testing.assert_close(results, outputs(full), rtol=2e-5, atol=1e-5)

    def gradients(p, out):
        return torch.autograd.grad(
            out[0][:, 0].sum() + out[1].sum() + out[2][:, 0, 0].sum(),
            (
                p.hand_observer.board_input.weight,
                p.actor_table.faces.weight,
                p.critic_table.faces.weight,
            ),
        )

    g = gradients(short, reduced)
    assert all(v.norm() > 0 for v in g)
    torch.testing.assert_close(gradients(full, results), g, rtol=3e-4, atol=2e-5)


@pytest.mark.parametrize("experiment", ["WQ", "WS"])
def test_unified_public_estimate_excludes_private_tiles_and_rival_queries(experiment):
    from vlm_rl.envs.mahjong.constants import PAD_HAND

    from .test_riichi_kan import deal

    p = policy_from_config(wk_config(experiment) | {"final_read": "unified"}).eval()
    v = deal([7] * 4 + [0, 3, 10, 13, 17, 18, 21, 23, 30], [33]).observation
    x = p._inputs([v])
    other = [t.clone() for t in x]
    other[0][:, 54:88] -= other[0][:, 20:54]
    other[0][:, 20:54] = 0
    other[1][:, :PAD_HAND, 1] = 1
    with torch.no_grad():
        _, pub, counts, waits, _ = p(x, observer_only=True)
        _, pub2, counts2, waits2, _ = p(other, observer_only=True)
    torch.testing.assert_close(pub, pub2)
    torch.testing.assert_close(counts[:, 0], counts2[:, 0])
    torch.testing.assert_close(waits.joint[:, 0], waits2.joint[:, 0])
    assert counts[0, 1:, 7, 1:].isneginf().all()
    assert not torch.equal(counts[:, 1:], counts2[:, 1:])

    reader = p.opponents.tiles
    d = reader.read.embed_dim
    q = torch.randn(1, 4, 34, d, requires_grad=True)
    private = torch.randn(1, 14, reader.memory.in_features, requires_grad=True)
    events = x[1][:, PAD_HAND:]
    history = torch.randn(1, 5 + events.size(1), d)
    own, _, rival = reader.joint_faces(
        q,
        history,
        torch.zeros(history.shape[:2], dtype=torch.bool),
        events,
        private,
        torch.zeros(1, 14, dtype=torch.bool),
    )
    g, b = torch.autograd.grad(
        own[0, 0, 0, 0], (q, private), retain_graph=True, allow_unused=True
    )
    assert b is None and not g[:, 1:].any()
    g, b = torch.autograd.grad(rival[0, 0, 0, 0], (q, private))
    assert b.norm() > 0 and g[:, 1].norm() > 0 and not g[:, [0, 2, 3]].any()
