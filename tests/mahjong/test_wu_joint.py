import torch

from experiments import mahjong_ppo
from experiments import mahjong_wu_joint as joint
from experiments.mahjong_parallel import policy_forward
from experiments.mahjong_wu_compat import fixtures
from vlm_rl.envs.mahjong import (
    hand_forecast,
    latency,
    wt_batch,
    wu_resident,
    wu_rollout,
)

from .test_t_inputs import policy
from .test_wu_tables import imported


@torch.inference_mode()
def test_merge_native_inputs_logits_and_followups():
    model = policy("WU")
    tables = list(fixtures())

    def packet(t, merge):
        lanes = imported(t)
        d = wu_resident.Dispatch(lanes)
        d.device_inputs = True
        d.joint = merge
        return wt_batch.encode_batch(model, lanes, tables=lanes, dispatch=d), d

    with wt_batch.feature_backend("cpu"), latency.collect() as timer:
        timer.start("normal")
        a, b, c = tables[:2], tables[2:8], tables[8:]
        live, _ = packet(a, False)
        inp, ref = policy_forward(model, live, "defense")
        refs = [model.action_logits(packet(t, False)[0]) for t in (b, c)]
        jobs = [joint.Request(model, *packet(t, True)) for t in (b, c)]
        job = joint.Request(model, *packet(a, True), True, "defense")
        joint.resolve([*jobs, job])
        assert timer.native["joint_main_saved"] == 2
        assert timer.native["joint_preview_saved"] >= 1
        assert timer.native["joint_live_prism_rows"] == len(b) + len(c)
        actual, out = job.dispatch.prepared_forward
        for x, y in zip(actual, inp, strict=True):
            torch.testing.assert_close(x, y, atol=1e-6, rtol=1e-5)
        for i in (0, 1, 2, -1):
            torch.testing.assert_close(out[i], ref[i], atol=1e-5, rtol=1e-5)
        ids = ref[0].argmax(1)
        torch.testing.assert_close(
            hand_forecast.selected_tensor(out[-2], job.obs, ids),
            hand_forecast.selected_tensor(ref[-2], live, ids),
            atol=1e-5,
            rtol=1e-5,
        )
        for request, y in zip(jobs, refs, strict=True):
            torch.testing.assert_close(
                request.dispatch.joint_logits, y, atol=1e-5, rtol=1e-5
            )


def test_two_waves_keep_actions_and_branch_targets(monkeypatch):
    monkeypatch.setenv("WU_DEVICE_INPUTS", "1")
    model = policy("WU")

    def run(merge):
        monkeypatch.setenv("WU_JOINT_INFERENCE", str(int(merge)))
        sup = {}
        with wt_batch.feature_backend("cpu"), latency.collect() as timer:
            paths, stats = mahjong_ppo.play(
                model,
                range(1279, 1283),
                game_type=169,
                start="tenpai",
                single_round=True,
                round_rewards=True,
                supervision=sup,
                branches_per_match=1,
                prism_selection=True,
                paired_walls=True,
                timer=timer,
                compact=True,
                prism_pipeline=True,
                prism_batch=8,
                rollout_cache=wu_rollout.Capture(),
            )
        if merge:
            assert (
                sum(
                    t["native"].get("joint_main_saved", 0)
                    for t in timer.completed.values()
                )
                > 0
            )
        return (
            [
                (s.action, s.reward, sup.get(("branch", id(s.obs))))
                for p in paths
                for s in p.steps
            ],
            stats["branch_steps"],
            stats["branch_pairs"],
        )

    a = run(False)
    assert a[-1] > 0
    assert run(True) == a
