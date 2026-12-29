"""The C++ compatibility runner executes the same view/quote joins as CUDA."""

from types import SimpleNamespace

import pytest
import torch

from experiments.mahjong_wu_compat import fixtures
from vlm_rl.envs.mahjong import (
    wt_batch,
    wt_kernels,
    wu_inputs,
    wu_jobs,
    wu_resident,
    wu_rollout,
)
from vlm_rl.envs.mahjong.wu_discard import ROW, Discards

from .test_t_inputs import policy
from .test_wu_tables import imported


@torch.inference_mode()
@pytest.mark.parametrize("extended", [False, True])
def test_resident_all_actions_no_archive(monkeypatch, extended):
    torch.manual_seed(1222)
    if extended:
        from .test_wu_ftt import build, mixed, ppo, setup

        model = mixed.policy_from_config(
            ppo.training_config(build(setup("--ftt-model")))
        ).eval()
        assert model.meld_visibility and model.opponent_style
    else:
        model = policy("WU").eval()
    with wt_batch.feature_backend("cpu"):
        tables = imported(list(fixtures()))
        reference = model._inputs(
            list(
                wt_batch.encode_batch(
                    model, tables, tables=tables, dispatch=wu_resident.Dispatch(tables)
                )
            ),
            fused_upload=False,
        )

        def reject(*args, **kwargs):
            pytest.fail("unexpected scalar reconstruction")

        for name in ("start_archive", "restore", "resolve"):
            monkeypatch.setattr(Discards, name, reject)
        dispatch = wu_resident.Dispatch(tables)
        dispatch.device_inputs = True
        rows = wt_batch.encode_batch(model, tables, tables=tables, dispatch=dispatch)
        assert dispatch.preview is None
        assert all(isinstance(o, wu_inputs.Key) for o in rows)
        actual = model._inputs(rows)
        assert len(actual) == 21
        if extended:
            calls = (actual[2][..., 0] == 3) | (actual[2][..., 0] == 4)
            assert (actual[15][..., 13][calls] > 0).all() and calls.any()
            assert not actual[15][..., 13:][~calls].any()
        for i in (0, 14):
            assert actual[i].is_contiguous()
            assert actual[i].untyped_storage().nbytes() == actual[i].nbytes
        for i, (x, y) in enumerate(zip(actual, reference, strict=True)):
            if i in (7, 20):
                assert not x[:, y.size(1) :].count_nonzero()
                x = x[:, : y.size(1)]
            torch.testing.assert_close(x, y, atol=1e-6 if i == 15 else 0, rtol=0)
        for x, y in zip(
            model(actual, action_values=True),
            model(reference, action_values=True),
            strict=True,
        ):
            torch.testing.assert_close(x, y, atol=1e-5, rtol=1e-5)
        for o in rows:
            assert wu_rollout.sizes(o) == tuple(
                actual[j].size(1) for j in (1, 2, 7, 16, 17)
            )


@torch.inference_mode()
def test_scheduled_pricing_uses_live_lanes_and_padded_offsets():
    # Reproduce a CUDA front after two lanes leave. The stride of the offset
    # table differs from the number of hands and the event stride is dynamic.
    with wt_batch.feature_backend("cpu"):
        model = policy("WU").eval()
        tables = imported(list(fixtures()))
        layout = wu_jobs.Layout(tables, "cpu")
        packet = wu_jobs.Packet(layout, tables, model.rank_utility, False)
        packet.device_inputs = True
        _, _, (extra, tokens, safety) = wt_kernels.run(
            layout.rows, layout.n, "cpu", layout.history, packet, layout=layout
        )
        n = len(tables)
        expected = model._inputs(packet.builder.encode(model))
        offsets = torch.as_tensor(layout.positions)
        offsets = torch.cat((offsets, offsets[:, -1:].expand(-1, 2)), 1)
        raw = torch.cat(
            (torch.from_numpy(packet.raw), torch.zeros(ROW * 5, dtype=torch.int16))
        )
        front = SimpleNamespace(
            pool=layout.pool,
            cap=(n + 2, 0, 0, layout.size + 5, 0, 129, 212),
            live=torch.tensor(
                [n, 0, 0, layout.size, 0, layout.stride, layout.width],
                dtype=torch.int32,
            ),
            raw=raw,
            safety=safety,
            tokens=tokens,
            extra=extra,
            meta=torch.cat(
                (torch.as_tensor(layout.meta), torch.zeros(5, 25, dtype=torch.int32))
            ),
            offsets=offsets,
            specs=layout.view_specs,
            forms=layout.form_specs,
            views=layout.views,
            events=layout.events,
            rows=layout.rows,
        )
        front.builder = wu_inputs.Builder.ahead(front, packet.utility)
        scheduled = wu_jobs.Scheduled(
            layout.pool,
            torch.tensor([t.slot for t in tables]),
            torch.zeros(n, dtype=torch.long),
            torch.full((n,), 2),
            2,
            None,
        )
        scheduled.fronts[0] = front
        report = scheduled.attach(torch.arange(3))
        scheduled.receive(report)
        assert torch.equal(front.input_sizes, packet.builder.summary)
        front.builder.bind(packet, front.input_sizes)
        # Reproduce a phantom 1m in the opposite player's projected
        # river. The 4m flag changes from no suji to half suji even though
        # declining tsumo has not discarded anything yet. Poison only the
        # redundant post rows, including the chi/pon candidates.
        meta = front.meta[: layout.size]
        post = meta[:, 1] >= 0
        assert post.any() and (meta[post, 1] > 0).any()
        assert (meta[post, 1] == 0).any()
        forecast = front.builder.rows[: layout.size, 1382:1518].view(-1, 4, 34)
        forecast[post, 2, 3] ^= (8 | 4) << 7
        forecast[post, 2, 2] ^= 128 << 7
        got = model._inputs(front.builder.encode(model))
        for x, y in zip(got, expected, strict=True):
            torch.testing.assert_close(x, y, atol=0, rtol=0)
        torch.testing.assert_close(
            got.predictions.opponents[0][-2].river_codes,
            expected.predictions.opponents[0][-2].river_codes,
            atol=0,
            rtol=0,
        )
        from experiments.mahjong_wu_compat import _compare_front_outputs

        _compare_front_outputs(model, got, expected)


@torch.inference_mode()
def test_preview_forward_only_batches_required_rows(monkeypatch):
    from experiments.mahjong_wu_progress import timing
    from play.mahjong.table import Table
    from vlm_rl.envs.mahjong import latency

    from .test_grouped_responses import chi_table

    model = policy("WU").eval()
    preview = model.preview_tensor
    sizes = []

    def record(batch):
        sizes.append(len(batch))
        return preview(batch)

    monkeypatch.setattr(model, "preview_tensor", record)
    with wt_batch.feature_backend("cpu"), latency.collect() as timer:
        timer.start("normal")
        for calls, expected in ((0, []), (1, [3]), (2, [3, 6])):
            # A single claimable 3m has three distinct chi options.
            tables = imported(
                [Table((), 1222, 169) for _ in range(8 - calls)]
                + [chi_table() for _ in range(calls)]
            )
            dispatch = wu_resident.Dispatch(tables)
            dispatch.device_inputs = True
            rows = wt_batch.encode_batch(
                model, tables, tables=tables, dispatch=dispatch
            )
            assert sizes == expected
            assert len(rows) == 8
            model(model._inputs(rows))
            timer.batch(8)
        timer.finish()
        stats = timer.completed["normal"]
        assert stats["native"]["device_inputs"] == 24
        assert stats["native"]["preview_meld_rows"] == 9
        assert stats["towers"]["preview_forward"] > 0
        assert stats["preview"]["measured"] == 2
        assert stats["preview"]["pending"] == 0
        assert stats["preview"]["prepare"] > 0
        assert stats["preview"]["infer"] >= stats["towers"]["preview_forward"]
        assert stats["preview"]["main_join"] > 0
        assert "후속 Actor 2/3배치  추가 9행" in timing(stats)
        assert "수집 시간 대비" in timing(stats)


def test_front_check_uses_matching_observer_batches():
    from experiments.mahjong_wu_compat import _compare_front_outputs
    from vlm_rl.envs.mahjong.preview_reuse import Inputs

    # Model two numerically distinct kernels for cached and full batches.
    seen = []

    def forward(batch, *, action_values):
        assert action_values
        reuse = isinstance(batch, Inputs) and batch.predictions is not None
        seen.append(reuse)
        if reuse:
            batch.predictions = None
        return batch[0] + (2e-5 if reuse else 0), batch[0], batch[0]

    def inputs(value=0.0):
        return Inputs((torch.tensor([value]),), [(0, 0, True)], object())

    _compare_front_outputs(forward, inputs(), inputs())
    assert seen == [True, True, False, False]
    with pytest.raises(AssertionError, match="WU reuse actor"):
        _compare_front_outputs(forward, inputs(2e-5), inputs())
    with pytest.raises(ValueError, match="preview reuse"):
        _compare_front_outputs(forward, inputs(), tuple(inputs()))


def test_actor_audit_binary_tsumo_drift():
    from experiments.mahjong_wu_compat import _actor_audit

    reference = torch.full((20, 20), -torch.inf)
    reference[:, :2] = torch.tensor([0.0, 0.00778])
    actual = reference.clone()
    actual[16:19, 1] += 1.60895288e-5
    with pytest.raises(AssertionError, match="3 / 400"):
        torch.testing.assert_close(actual, reference, rtol=1e-5, atol=1e-5)
    assert "greedy_changed=0 sampled_changed=0" in _actor_audit(actual, reference)

    for change in (float("nan"), float("inf"), -float("inf"), 0.01):
        actual[18, 1] = change
        with pytest.raises(AssertionError):
            _actor_audit(actual, reference)


def test_actor_audit_rejects_changed_decisions_and_distributions():
    from experiments.mahjong_wu_compat import _actor_audit

    x = torch.tensor([[0.0, 0.0]])
    with pytest.raises(AssertionError, match="greedy_changed=1"):
        _actor_audit(x, x + torch.tensor([[0.0, 1.6e-5]]))
    boundary = torch.tensor([[0.37, 0.63]]).log()
    with pytest.raises(AssertionError, match="sampled_changed=1"):
        _actor_audit(
            boundary - torch.tensor([[1e-5, 0.0]]),
            boundary + torch.tensor([[1e-5, 0.0]]),
        )
    with pytest.raises(AssertionError, match="tv_max"):
        _actor_audit(x, x + torch.tensor([[3e-5, -3e-5]]))
    with pytest.raises(AssertionError, match="logit_max"):
        _actor_audit(x, x + 1e-3)
