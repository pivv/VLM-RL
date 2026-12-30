from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from experiments import mahjong_counterfactual as cf
from experiments.mahjong_parallel import infer
from experiments.mahjong_wu_compat import response_views
from experiments.mahjong_wu_schedule import TrialSchedule
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import wu_contrasts
from vlm_rl.envs.mahjong.policy import MahjongPolicy, encode

from .test_wu_schedule import setup_rows


def proposal(choices, shape=None, safety=None, outcomes=None):
    shape = shape if shape is not None else torch.zeros(1, 14, 6)
    safety = safety if safety is not None else torch.zeros(1, 14, 3)
    outcomes = outcomes if outcomes is not None else torch.zeros(1, 0, 232)
    return wu_contrasts.hints(choices, shape, safety, outcomes, torch.tensor([0]))[
        0
    ].tolist()


def test_pass_all_chis_even_if_red_or_second_mask_word():
    choices = torch.zeros((1, 40, 11), dtype=torch.long)
    choices[0, 0, 0] = 2
    choices[0, [1, 2, 3, 28], 0] = 3
    table = SimpleNamespace(
        choices=[SimpleNamespace(kind="pass" if i == 0 else "chi") for i in range(40)]
    )
    root = cf.Root(1, 2, "chi", (2, 0), table, 12)
    wu_contrasts.expand(root, proposal(choices))
    assert root.actions == (2, 0, 1, 3, 28)


def test_real_chi_choices_skip_interchangeable_copies():
    o = next(
        o
        for o in response_views()
        if len(o.choices) == 4 and o.choices[1].kind == "chi"
    )
    choices = torch.as_tensor(encode(o).choices).unsqueeze(0)
    assert choices[0, :, 0].tolist() == [2, 3, 0, 3]
    root = cf.Root(1, 2, "chi", (0, 1), o, 12)
    wu_contrasts.expand(root, proposal(choices))
    assert root.actions == (0, 1, 3)


def test_tempo_blends_each_gap_with_its_own_frozen_prior():
    class Policy:
        def _inputs(self, obs):
            return obs

        def __call__(self, obs, *, action_values):
            assert len(obs) == 1 and action_values
            return torch.zeros(1, 3), None, torch.tensor([[0.5, 0.25, 1.0]])

    obs = object()
    path = SimpleNamespace(steps=[SimpleNamespace(obs=obs)])
    pair = cf.Comparison(0, 1, 6000, additional=(cf.Comparison(0, 2, -4000),))
    labels = {("branch", id(obs)): pair}
    cf.review_before(Policy(), [path], labels, tempo_gain=0.25, scale=8000)
    targets = labels["branch", id(obs)].contrasts()
    assert [(c.gap, c.q_target_gap) for c in targets] == [(6000, 0), (-4000, 2000)]


@pytest.mark.parametrize("practice", [True, False])
def test_review_defers_only_sample_details_without_changing_targets(practice):
    from experiments.mahjong_wu_diagnostics import review_sample

    class Model:
        central = decision_tokens = True

        def _inputs(self, obs):
            n = len(obs)
            tiles = torch.zeros(n, 16, 9, dtype=torch.int64)
            tiles[:, 14, 0] = torch.tensor(obs)
            return torch.tensor(obs)[:, None], tiles, torch.ones(n, 3, 6)

        def __call__(self, inputs, *, action_values, **kwargs):
            assert kwargs == ({"practice": True} if practice else {"vector_q": True})
            ids = inputs[0][:, 0]
            logits = torch.tensor([1.0, 0.0, -torch.inf]).repeat(len(ids), 1)
            q = torch.stack((ids % 2, 1 - ids % 2, ids * 2), dim=1).float()
            return logits, None, q if practice else q[..., None].expand(-1, -1, 4)

        def action_logits(self, obs):
            return torch.tensor([1.0, 0.0, -torch.inf]).repeat(len(obs), 1)

    steps = [SimpleNamespace(obs=i, action=0) for i in range(1, 31)]
    paths = [SimpleNamespace(steps=steps)]
    model = Model()

    def run(width, batches):
        labels = {
            ("branch", id(s.obs)): cf.Comparison(0, 1, 900, "chi", (800, 1000), s.obs)
            for s in steps
            if s.obs != 4
        }
        before = cf.review_before(
            model,
            paths,
            labels,
            batch_size=width,
            tempo_gain=0.25,
            scale=1000,
            practice=practice,
            audit_batches=batches,
        )
        stats = cf.review_after(model, before, batch_size=width)
        records = stats.pop("branch_reviews")
        if batches is not None:
            assert [len(b.actions) for b in batches] == [7, 7, 7, 7, 1]
            assert all("hand" not in r for r in records)
        sampled = review_sample(records, 6, batches or ())
        assert len(sampled) == 12
        for r in sampled:
            assert r["state"] == [r["seed"]]
            assert len(r["public"]) == 1 and r["public"][0][0] == r["seed"]
            assert [a[0] for a in r["actions_p_q_tiles"]] == [0, 1]
            assert r["q_top"] == 1 - r["seed"] % 2
        return stats, sampled, [p.q_target_gap for p in labels.values()]

    assert run(7, []) == run(3, None)


def test_discard_contrasts_use_public_evidence_and_do_not_expand_riichi():
    choices = torch.zeros((1, 6, 11), dtype=torch.long)
    choices[0, :, 0] = 1
    choices[0, :, 2] = torch.arange(1, 7)
    choices[0, 5, 1] = 1
    table = SimpleNamespace(
        choices=[
            SimpleNamespace(kind="riichi" if i == 5 else "discard", tiles=[4 * i])
            for i in range(6)
        ]
    )
    baseline = cf.Root(1, 2, "discard", (0, 1), table, 12)
    shape = torch.zeros(1, 14, 6)
    shape[0, 2, 4] = 3 / 32
    safety = torch.zeros(1, 14, 3)
    safety[0, 3, 0] = 1
    outcomes = torch.zeros(1, 1, 232)
    outcomes[0, 0, [0, 3, 22, 23]] = torch.tensor([5.0, 1.0, 1.0, 8000.0])
    for features, want in [
        ({}, None),
        ({"shape": shape}, 2),
        ({"safety": safety}, 3),
        ({"outcomes": outcomes}, 4),
    ]:
        root = replace(baseline)
        hint = proposal(choices, **features)
        wu_contrasts.expand(root, hint)
        assert root.actions == ((0, 1) if want is None else (0, 1, want))
        locked = replace(baseline, actions=(0, 5))
        wu_contrasts.expand(locked, hint)
        assert locked.actions == (0, 5)


def test_mixed_actions_reuse_anchor_across_walls():
    engine, tables = setup_rows(14)
    roots = [
        cf.Root(10, 1, "chi", (0, 2, 1, 3), tables[0, None], 1),
        cf.Root(12, 2, "discard", (0, 1, 2), tables[1, None], 2),
    ]
    it = iter(tables.values())
    lanes = [
        (i, j, k, next(it), None)
        for i, r in enumerate(roots)
        for j in range(2)
        for k in range(len(r.actions))
    ]
    run = TrialSchedule(engine, lanes, roots, lambda *_: None)
    assert run.arm_jobs(roots)[:, 3].tolist() == [0, 2, 1, 3] * 2 + [0, 1, 2] * 2
    engine.states[run.slot, 4 + run.seats] = 250 + torch.arange(
        14, dtype=engine.states.dtype
    )
    _, gaps = run.outcomes(None, False, None, 2, Counter())
    assert gaps == [[100, 100], [200, 200], [300, 300], [100, 100], [200, 200]]


def test_wide_pair_deltas_match_separate_frozen_rollouts():
    torch.manual_seed(208)
    table = Table((), 1222, 169)
    policy = MahjongPolicy(16, 1).eval()
    root = cf.Root(1222, 1, "discard", (0, 1, 2), table, 99)

    def settle(actions):
        targets, counts = {}, Counter()
        cf.evaluate(
            [replace(root, actions=actions)],
            2,
            lambda *_: policy,
            infer,
            targets,
            counts,
            paired_walls=True,
        )
        return targets["branch", 1], counts

    combined, counts = settle(root.actions)
    assert counts["branch_rollouts"] == 6 and counts["branch_pairs"] == 1
    assert counts["branch_wide_roots"] == 1 and counts["branch_extra_actions"] == 1
    for actual in combined.contrasts():
        single, _ = settle((0, actual.alternative))
        assert replace(actual, additional=()) == single


def test_losses_average_per_decision_including_ties_and_temporal_targets():
    base = cf.Comparison(0, 1, 6000, q_target_gap=3000)
    more = cf.Comparison(0, 2, -4000, q_target_gap=-2000)
    pair = replace(base, additional=(more,))
    values = torch.tensor([[1.0, 2.0, 4.0], [-torch.inf, 3.0, 4.0]], requires_grad=True)
    table, n = cf._pack_comparisons([(0, pair)], 2, values.device)
    assert n == 1
    for loss in (cf.preference_sum, lambda x, c: cf.q_gap_sum(x, c, scale=8000)):
        actual = loss(values, table)
        expected = (loss(values, [base, None]) + loss(values, [more, None])) / 2
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual, loss(values, [pair, None]))
        (grad,) = torch.autograd.grad(actual, values)
        assert grad.isfinite().all() and not grad[1].any() and grad[0, 2] != 0


def test_six_uses_own_q_without_leaking_ron_targets_into_its_top_three():
    choices = torch.zeros(1, 10, 11, dtype=torch.long)
    choices[0, :, 0] = 1
    choices[0, :, 2] = torch.arange(1, 11)
    choices[0, 8, 1] = 1  # riichi
    choices[0, 9, 0] = 0  # interchangeable copy
    table = SimpleNamespace(
        choices=[
            SimpleNamespace(kind="riichi" if i == 8 else "discard", tiles=[i * 4])
            for i in range(10)
        ]
    )
    labels = torch.full((1, 926), -1, dtype=torch.int16)
    row = labels[0, :820].view(4, 205)
    row[:3, 0] = torch.tensor([1, 0, 1])
    row[0, 35:43] = 0
    row[2, 35:43] = 0
    row[0, 35 + 3] = 1
    row[2, 35 + 4] = 1
    row[2, 35 + 7] = -1  # unknown, cannot clear it using just the first opponent
    q = torch.tensor([[0.0, 0.1, 0.2, 1.0, 0.8, 0.6, 0.5, 0.3, 5.0, 7.0]])
    logits = torch.tensor([[9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 10.0, 100.0]])

    def hints():
        return wu_contrasts.hints(
            choices,
            torch.zeros(1, 14, 6),
            torch.zeros(1, 14, 3),
            torch.zeros(1, 0, 232),
            torch.tensor([0]),
            logits,
            q,
            labels,
        )[0].tolist()

    hint = hints()
    assert hint[wu_contrasts.HINTS :] == [0, 0, 3, 4, 5, 1, 5, 6, 1, 1]
    root = cf.Root(1, 1, "discard", (1, 0), table, 16)
    wu_contrasts.expand(root, hint)
    assert root.actions[:5] == (1, 0, 3, 4, 5)
    comparisons = [cf.Comparison(1, i, float(i)) for i in root.actions[1:]]
    counts = Counter()
    wu_contrasts.account(root, comparisons, counts)
    assert counts["defense.q_win"] == counts["defense.q_hit"] == 1
    assert counts["defense.q3_exit"] == counts["defense.q3_known"] == 1
    assert counts["defense.exposure.discard.q_only"] == 1
    # Actor label is diagnostic only. Missing is different from no ron.
    row[2, 35] = -1
    unknown = cf.Root(1, 1, "discard", (1, 0), table, 16)
    wu_contrasts.expand(unknown, hints())
    assert unknown.actions == root.actions
    wu_contrasts.account(unknown, comparisons, counts)
    assert counts["defense.exposure.discard.unknown"] == 1
    row[2, 35] = 0

    # Even if Q's whole shortlist is dangerous, keep all three. If they
    # overlap the anchor pair, use spare slots to explore actual escapes.
    row[0, 35 + 5] = 1
    row[2, 35 + 7] = 0
    hint = hints()
    assert hint[wu_contrasts.HINTS :] == [0, 0, 3, 4, 5, 1, 6, 7, 1, 0]
    hint[2:6] = [1, 2, 0, -1]
    modes = set()
    sizes = Counter()
    for seed in range(500):
        root = cf.Root(seed, 1, "discard", (3, 4), table, 16)
        again = replace(root)
        wu_contrasts.expand(root, hint)
        wu_contrasts.expand(again, hint)
        assert root.actions == again.actions
        assert root.actions[:3] == (3, 4, 5)
        assert len(set(root.actions)) == len(root.actions) and max(root.actions) < 8
        mode, added, *_ = root.sampling
        modes.add(mode)
        sizes[len(root.actions)] += 1
        if mode == "safe2":
            assert root.actions[3:5] == (6, 7) and added == 2
        if mode == "safe1":
            assert root.actions[3] == 6 and added == 1
    assert set(sizes) == {5, 6} and 20 < sizes[6] < 80
    assert modes == {"hand", "safe1", "safe2"}
    # A missing target is never a certified safe pick. It does not affect Q.
    row[2, 35 + 5] = row[0, 35 + 5] = -1
    assert hints()[wu_contrasts.HINTS :] == [0, 0, 3, 4, 5, 1, 6, 7, 1, -1]
    row[:3, 35:43] = 0
    assert hints()[wu_contrasts.HINTS :] == [0, -1, 3, 4, 5, 1, -1, -1, -1, -1]
    q[0, 4] = float("nan")
    assert hints()[wu_contrasts.HINTS :] == [0, -1, 0, 1, 2, 0, -1, -1, -1, -1]
    q = None
    assert hints()[wu_contrasts.HINTS :] == [0, -1, 0, 1, 2, 0, -1, -1, -1, -1]


def test_seven_reserves_second_rule_even_when_q_and_original_pair_are_disjoint():
    choices = torch.zeros(1, 10, 11, dtype=torch.long)
    choices[0, :, 0] = 1
    choices[0, :, 2] = torch.arange(1, 11)
    choices[0, 9, 1] = 1
    hand = torch.tensor([[1, 2, 3, 4, 5, 39, 6, 7, 8, 9]])
    table = SimpleNamespace(
        choices=[
            SimpleNamespace(
                kind="riichi" if i == 9 else "discard", tiles=[4 * ((tile - 1) % 34)]
            )
            for i, tile in enumerate(hand[0].tolist())
        ]
    )
    hint = wu_contrasts.hints(
        choices,
        torch.zeros(1, 14, 6),
        torch.zeros(1, 14, 3),
        torch.zeros(1, 0, 232),
        torch.tensor([0]),
        torch.zeros(1, 10),
        torch.tensor([[0.0, 1.0, 7.0, 6.0, 4.0, 8.0, 2.0, 3.0, 0.0, 10.0]]),
        hand=hand,
        seven=True,
        risk=torch.arange(14).float()[None],
    )[0].tolist()
    assert len(hint) == wu_contrasts.SEVEN_HINTS
    assert hint[2:8] == [1, 2, 3, 4, 6, 7]
    assert hint[-8:-5] == [5, 2, 3]
    counts = Counter()
    for seed in range(500):
        root = cf.Root(seed, 2, "discard", (0, 1), table, 99)
        alternate = replace(root)
        wu_contrasts.expand(root, hint)
        wu_contrasts.expand(alternate, hint)
        assert root.actions == alternate.actions
        assert root.actions[:5] == (0, 1, 5, 2, 3)
        assert root.actions[5] in (6, 7)
        assert len(set(root.actions)) == len(root.actions) in (6, 7)
        assert not set(root.actions) & {4, 9}
        wu_contrasts.account(root, [], counts)
    assert counts["defense.rule2"] == 500
    assert 20 < counts["defense.random_added"] == counts["defense.seventh"] < 80
    # With only five legal faces left, never duplicate the Q representative.
    hint[0] = 63
    root = cf.Root(1, 2, "discard", (0, 1), table, 99)
    wu_contrasts.expand(root, hint)
    assert root.actions == (0, 1, 5, 2, 3)
    wu_contrasts.account(root, [], counts)
    assert counts["defense.rule2"] == 500


def test_six_original_pair_outside_top_three_and_short_hand():
    table = SimpleNamespace(
        choices=[SimpleNamespace(kind="discard", tiles=[i * 4]) for i in range(8)]
    )
    root = cf.Root(1, 2, "discard", (4, 5), table, 99)
    for bits, n in ((255, 5), (63, 5), (55, 5), (51, 4)):
        candidate = replace(root)
        wu_contrasts.expand(
            candidate, [bits, 0, 6, 7, 2, 1, 7, -1, 0, 1, 2, 1, -1, -1, -1, -1]
        )
        assert candidate.actions[:2] == (4, 5)
        assert set(candidate.actions[:n]) == {
            i for i in (0, 1, 2, 4, 5) if bits & (1 << i)
        }
        assert all(bits & (1 << i) for i in candidate.actions)


def test_q_prefers_drawn_copy_and_looks_up_ron_on_first_legal_copy():
    choices = torch.zeros(1, 6, 11, dtype=torch.long)
    choices[0, :, 0] = 1
    choices[0, :, 2] = torch.arange(1, 7)
    # A held five, the drawn five, and the red five compete for one spot.
    tiles = torch.tensor([[5, 5, 39, 6, 7, 8]])
    labels = torch.zeros(1, 926, dtype=torch.int16)
    labels[0, 0] = 1
    labels[0, 35:38] = torch.tensor([1, -1, 1])
    hint = wu_contrasts.hints(
        choices,
        torch.zeros(1, 14, 6),
        torch.zeros(1, 14, 3),
        torch.zeros(1, 0, 232),
        torch.tensor([0]),
        torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, -torch.inf]]),
        torch.tensor([[5.0, 6.0, 4.0, 3.0, 2.0, 10.0]]),
        labels,
        tiles,
    )[0].tolist()
    assert hint[wu_contrasts.HINTS :] == [4, 0, 1, 3, 4, 1, 3, 4, 1, 1]
    assert not hint[0] & (1 << 5)
