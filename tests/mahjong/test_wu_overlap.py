"""WU branch admission, original-match refill and paired stream ownership."""

from random import Random
from types import SimpleNamespace

import pytest
import torch

from experiments import mahjong_wu_joint as joint
from experiments.mahjong_counterfactual import PairedPipeline
from experiments.mahjong_wu_schedule import Progress, TrialSchedule

from .test_wu_schedule import setup_rows


def test_sealed_partial_wave_launches_before_join_and_is_independent_of_polling():
    def collect(eager):
        starts = []

        def run(roots):
            starts.append([r.seed for r in roots])
            n = sum(len(r.actions) for r in roots)
            yield n
            yield joint.Pending(0, [], n)  # preview with no ready decisions
            yield 0
            yield joint.Pending(n, [], n)
            yield n

        # Two sources have only terminal moves. Count them toward the end
        # marker even though neither contributes a candidate.
        p = PairedPipeline(16, run, sources=12)
        for i in range(12):
            row = SimpleNamespace(seed=i, actions=range(3 if i == 3 else 2))
            p.publish(([] if i in (2, 10) else [row],))
            if i == 9:
                p.end_batch()
            if eager:
                p.tick()
                p.flush()
        while p.tick() is not None:
            p.flush()
            assert p.running <= p.budget
        assert p.completed == p.launched == 10
        assert p.pending_steps == p.remaining == 0 and not p.staged
        assert p.early_roots == 3
        assert p.live_steps == 42
        assert p.tick(drain=True) is None
        return starts

    assert collect(True) == collect(False) == [[0, 1, 3, 4, 5, 6, 7], [8, 9], [11]]


def test_long_arms_do_not_block_the_fourth_wave():
    starts, finished = [], []

    def run(roots):
        starts.append(tuple(roots))
        yield 4 * len(roots)
        for _ in range(6):
            yield joint.Pending(1, [], 1)
            yield 1
        finished.extend(roots)

    p = PairedPipeline(12, run, sources=26, repeats=2)
    for i in range(26):
        p.publish(([i],))
    for _ in range(3):
        p.tick()
        p.flush()
    assert len(starts) >= 4 and not finished
    assert p.peak == p.budget == 48
    while p.tick(drain=True) is not None:
        p.flush()
        assert p.running <= p.budget
        assert sum(p.resident.values()) <= 2 * p.budget
    assert p.completed == 26 and sorted(finished) == list(range(26))
    assert not p.resident and not p.live


def test_small_pack_can_use_configured_budget_for_wide_actions():
    def run(rows):
        yield sum(len(r.actions) for r in rows) * 2

    p = PairedPipeline(4, run, sources=4, repeats=2, arm_budget=32)
    for i in range(4):
        p.publish(([SimpleNamespace(actions=range(4))],))
    assert p.tick() == p.peak == 32
    assert p.tick() == 0
    assert p.tick() is None and p.completed == 4


def test_joint_inference_uses_space_next_to_live_tables(monkeypatch):
    sizes = [900, 800, 300, 200]
    monkeypatch.setenv("WU_PRISM_OVERLAP", "1")
    assert list(joint.bounded(sizes, int, 1200)) == [[900, 300], [800, 200]]
    monkeypatch.setenv("WU_PRISM_OVERLAP", "0")
    assert list(joint.bounded(sizes, int, 1200)) == [[900], [800, 300], [200]]


def test_normal_limit_releases_a_lane_only_at_match_end(monkeypatch):
    monkeypatch.setenv("WU_DEVICE_RNG", "1")
    engine, tables = setup_rows(3)
    flow = Progress(
        engine,
        tables,
        [[0] * 4] * 3,
        [[True] * 4] * 3,
        grp=None,
        utility=[1, 0, 0, -1],
        scale=50,
        rank_only=False,
        single_round=False,
        record=False,
        normal_limit=2,
    )
    assert flow.read()[0] == [(0, [(0, None), (1, None)])]
    engine.states[1, 23] = 1
    flow.advance()
    groups, deal, done = flow.read()
    assert groups == [(0, [(0, None), (1, None)])]
    assert deal == [tables[0, None]] and not done
    engine.states[2, 23:25] = 1
    flow.advance()
    groups, _, done = flow.read()
    assert groups == [(0, [(0, None), (2, None)])]
    assert done == [(1, None)]
    assert flow.uniforms[2].item() == Random(8).random()
    assert flow.count == 4


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires a GPU"
            ),
        ),
    ],
)
def test_paired_rng_expansion_preserves_independent_streams(monkeypatch, device):
    monkeypatch.setenv("WU_DEVICE_RNG", "1")
    engine, tables = setup_rows(6)
    engine.states = engine.states.to(device)
    root = SimpleNamespace(seed=12, nonce=745, actions=(0, 1, 2), table=tables[0, None])
    active = [(0, i // 3, i % 3, t, None) for i, t in enumerate(tables.values())]
    a = TrialSchedule(engine, active, [root], lambda *_: None, paired_rng=True)
    refs = [Random(f"745:{i // 3}:{s}") for i in range(6) for s in range(4)]
    for positions in ([0, 4, 8, 12, 16, 20], [0, 9, 12, 23], [0, 4, 8, 12, 16, 20]):
        actual = a.rng.draw(torch.tensor(positions, device=device))
        assert actual.tolist() == [refs[j].random() for j in positions]


def test_resume_keeps_policy_and_changes_only_runtime_limits():
    from experiments import mahjong_ppo as ppo
    from experiments import mahjong_wu_args as options
    from experiments import mahjong_wu_scale as scale

    from .test_wu_scale import build, cli

    initial = options.settings(cli("--critic-mode", "vrpo", "--practice-pack", "4"), 2)
    initial.pop("normal_tables_per_gpu")  # existing server manifest
    args = build(initial)
    cfg = ppo.training_config(args)
    initial["schedule"] = [j.task for j in scale.from_config(cfg)]
    resumed = options.settings(
        cli("--normal-tables-per-gpu", "768", "--practice-prism-batch", "4096"),
        2,
        initial,
        completed=86,
    )
    after = ppo.training_config(build(resumed))
    assert resumed["normal_tables_per_gpu"] == 768
    assert resumed["practice_prism_batch"] == 4096
    assert scale.from_config(cfg) == scale.from_config(after)
    assert ppo.compatible_resume(cfg, after, completed=86)


def test_overlap_report_preserves_old_timing_rows():
    from experiments.mahjong_wu_profile import summarize, tower_ms

    a = {"batches": 3, "towers": {"observer": 0.060, "actor": 0.090}, "wall": {}}
    b = {"batches": 1, "towers": {"observer": 0.020}, "wall": {}}
    old = {"start": "yaku", "collector_latency": [{"practice": a}]}
    new = {
        "start": "yaku",
        "collector_latency": [{"practice": b}],
        "prism_overlap_workers": 2,
        "prism_queue_budget": 200,
        "prism_queue_idle": 20,
        "prism_unstarted_pairs": 8,
        "prism_prep_ready": 1,
        "prism_prep_workers": 2,
    }
    assert tower_ms([a, b]) == {"observer": 20, "actor": 22.5}
    report = summarize([old, new])[0]
    assert report["inference_ms_per_batch"]["practice"] == tower_ms([a, b])
    queue = report["prism_overlap"]
    assert queue["updates"] == 1 and queue["queued_utilization"] == 0.9
    assert queue["unstarted_pairs"] == 8 and queue["prep_workers"] == 2


def test_optimizer_detail_is_sampled_and_never_added_twice(monkeypatch):
    from experiments.mahjong_wu_profile import ppo_text
    from vlm_rl.envs.mahjong import latency

    clock = iter(range(200))
    monkeypatch.setattr(latency, "perf_counter", lambda: next(clock))
    x = torch.zeros(1)
    timer = latency.LearnerTimer(x, 256)
    for i in range(17):
        timer.mark()
        assert bool(timer.detail) == (i in (0, 16))
        if timer.detail:
            with timer.forward_detail():
                parts = latency.forward_timer()
                parts.mark(x)
                parts.mark(x, "observer")
                parts.mark(x, "actor")
                parts.mark(x, "critic")
        assert latency.forward_timer() is None
        timer.mark("forward")
        if timer.detail:
            timer.detail.mark(x)
            timer.detail.mark(x, "prediction_loss")
        timer.mark("loss")
        timer.mark("backward")
        timer.mark("step")
    row = timer.report(17)
    assert row["detail_samples"] == 2 and row["measured_steps"] == 17
    assert row["detail_ms_per_step"] == dict.fromkeys(
        ["observer", "actor", "critic", "prediction_loss"], 1000
    )
    assert set(row["ms_per_step"]) == {"forward", "loss", "backward", "step"}
    assert "예측 손실·진단 1000.0ms" in ppo_text(row)


def test_dense_refill_uses_freed_lanes_before_old_threshold(monkeypatch):
    def run(roots):
        yield len(roots) * 2
        for _ in range(4):
            yield joint.Pending(len(roots), [], len(roots))
            yield len(roots)
        finished.extend(roots)

    monkeypatch.setenv("WU_COLLECT_FAST", "1")
    finished = []
    p = PairedPipeline(32, run, sources=80)
    for i in range(80):
        p.publish(([i],))
    assert p.tick() == 64
    p.tick()
    p.flush()
    p._admit(False)
    assert list(p.resident.values()) == [32, 32, 16, 16]
    while p.tick(drain=True) is not None:
        p.flush()
        assert p.running <= p.budget
        assert sum(p.resident.values()) <= 2 * p.budget
    assert sorted(finished) == list(range(80))


def test_larger_prism_batches_without_growing_live_critic():
    jobs = [
        SimpleNamespace(live=i == 0, n=n) for i, n in enumerate((1024, 450, 1024, 900))
    ]
    groups = list(joint.bounded(jobs, lambda j: j.n, 2048, 1536))
    assert groups == [jobs[:2], jobs[2:]]


@pytest.mark.parametrize("fast", [False, True])
def test_prism_drain_groups_only_unstarted_roots_by_public_remaining(monkeypatch, fast):
    from experiments.mahjong_counterfactual import Root
    from vlm_rl.envs.mahjong import latency, wu_table

    monkeypatch.setenv("WU_COLLECT_REFILL", str(int(fast)))
    issued = []
    roots = []
    for i in range(140):
        table = wu_table.Lane(i, 169)
        table._row = [0] * 9 + [i * 23 % 60]
        roots.append(Root(i, i, "test", tuple(range(2 + i % 3)), table, 100 + i))

    def run(group):
        issued.extend(group)
        n = sum(len(r.actions) for r in group) * 2
        yield n
        yield joint.Pending(1, [], 1)
        yield 1

    p = PairedPipeline(32, run, repeats=2, sources=2, arm_budget=128)
    p.publish((roots[:50],))
    p.tick()
    p.flush()
    first = len(issued)
    assert 0 < first < 50 and issued == roots[:first]
    p.publish((roots[50:],))
    with latency.collect() as timer:
        timer.start("prism")
        while p.tick(drain=True) is not None:
            p.flush()
            assert p.running <= p.budget
            assert sum(p.resident.values()) <= 2 * p.budget
        assert timer.native["prism_sorted_roots"] == (len(roots) - first if fast else 0)
        assert timer.native["prism_wave_steps"] >= timer.native["prism_ticks"] > 0
    tail = roots[first:]
    if fast:
        tail.sort(key=lambda r: r.table.remaining, reverse=True)
    assert issued == roots[:first] + tail
    assert p.completed == p.launched == len(roots)
    assert not p.pending_steps and not p.cuts


@pytest.mark.parametrize("parts", [3, 4])
def test_dense_refill_size_and_block_counters(monkeypatch, parts):
    from experiments.mahjong_wu_profile import acceleration, acceleration_text
    from vlm_rl.envs.mahjong import latency

    monkeypatch.setenv("WU_COLLECT_REFILL", "1")
    launched = []

    def run(group):
        n = sum(len(root.actions) for root in group) * 2
        launched.append(n)
        yield n
        yield joint.Pending(n // 2, [], n // 2)
        yield n // 2

    p = PairedPipeline(
        48, run, sources=1, repeats=2, arm_budget=192, refill_parts=parts
    )
    roots = [SimpleNamespace(actions=(0, 1)) for _ in range(400)]
    p.publish((roots,))
    with latency.collect() as timer:
        timer.start("prism")
        while p.tick(drain=True) is not None:
            p.flush()
            assert p.running <= 192 and sum(p.resident.values()) <= 384
        text = acceleration_text(acceleration([{"native": timer.native}]))
    assert launched[:3] == [96, 96, 192 // parts]
    assert sum(launched) == 1600 and p.completed == len(roots)
    assert "보충 대기 사유" in text and "가동 상한" in text
