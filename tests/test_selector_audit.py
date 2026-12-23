from random import Random

import pytest
import torch

from experiments.policy import WagerTransformer
from experiments.selector_audit import (
    batches,
    diversity_weight,
    rank_batch,
    reference,
    td_target,
)
from experiments.wager_diagnostics import rollouts
from vlm_rl.envs.blackjack import DECLINE, INSURE, Blackjack
from vlm_rl.neighborhood import LatentBank
from vlm_rl.rollout import PolicyStep, Rollout


@pytest.mark.parametrize("causal", [True, False])
@torch.no_grad()
def test_shared_readout_reproduces_both_heads(causal):
    policy = WagerTransformer(causal=causal).eval()
    inputs = policy._inputs([Blackjack().reset(i) for i in range(16)])
    h = policy.encode(inputs)
    logits, v = policy(inputs)
    assert h.shape == (16, 32)
    torch.testing.assert_close(
        policy.actor(h).masked_fill(~inputs[-1], -torch.inf), logits
    )
    torch.testing.assert_close(policy.critic(h).squeeze(-1), v)


def test_knn_uses_all_visits_for_rarity_but_matching_legal_masks_for_counts():
    x = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    legal = torch.tensor([[1, 1, 0], [1, 0, 1], [1, 0, 1]], dtype=torch.bool)
    bank = LatentBank(x, legal, torch.tensor([1, 2, 2]))
    query = torch.tensor([[5.0, 0.0], [0.0, 4.0]])
    masks = legal[[1, 0]]
    result = bank.query(query, masks, k=2, chunk=1)
    assert result.radius.tolist() == pytest.approx([1, 1])
    assert result.support.tolist() == [2, 1]
    assert result.taken.tolist() == [[0, 0, 2], [0, 1, 0]]
    missing = result.missing(masks, minimum=2)
    assert missing[0].item() == 0.5 and missing[1].isnan()
    assert bank.query(query, masks, k=2).taken.equal(result.taken)
    assert bank.query(query, masks, k=1).radius.tolist() == pytest.approx([0, 0])
    with pytest.raises(ValueError):
        LatentBank(x, legal, torch.tensor([2, 2, 2]))


def test_td_includes_terminal_reward_and_bootstraps_on_truncation():
    steps = (PolicyStep(None, 0, 0.0, 0.0, -0.2), PolicyStep(None, 0, -2.0, 0.0, 0.4))
    episode = Rollout(steps, 0.0, True, False)
    assert td_target(episode, 0) == 0.4
    assert td_target(episode, 1) == -2.0
    assert td_target(Rollout(steps[:1], 0.7, False, True), 0) == 0.7


def test_diversity_uses_cosine_not_vector_norm():
    h = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    assert diversity_weight(h, []).tolist() == [1, 1]
    assert diversity_weight(h, [h[0] * 3]).tolist() == pytest.approx([0, 1 / 1.01])


@torch.no_grad()
def test_frozen_bank_ranking_needs_no_chart_or_guide(monkeypatch):
    models = [WagerTransformer().eval() for _ in range(2)]

    def forbidden(*args, **kwargs):
        raise AssertionError("not available during selection")

    monkeypatch.setattr(models[0], "encode", forbidden)
    monkeypatch.setattr("experiments.wager_codebook.initial_values", forbidden)
    # Draw old decisions, but never store the old representation.
    monkeypatch.setattr(
        models[0], "act_batch", lambda obs: [(s.legal[0], 0.0, 0.0) for s in obs]
    )
    bank = reference(models, 123, 256)
    monkeypatch.undo()
    monkeypatch.setattr("experiments.wager_codebook.initial_values", forbidden)
    monkeypatch.setattr("experiments.wager_codebook.cases", forbidden)
    batch = next(batches(models[-1], 55, 128))
    previous = []
    rows = {
        r["method"]: r
        for _, r in rank_batch(models, bank, batch, Random(2), previous, [])
    }
    assert rows["untried"]["episode"] == rows["diverse_untried"]["episode"]
    assert rows["diverse_only"]["episode"] == rows["random"]["episode"]
    assert len(previous) == 1
    assert rows["entropy"]["entropy"] >= rows["random"]["entropy"]
    assert "optimal" not in rows["random"]


def test_insurance_probe_starts_before_dealer_peek():
    env = Blackjack()
    obs = next(o for seed in range(100) if INSURE in (o := env.reset(seed)).legal)

    class AlwaysStand:
        def act_batch(self, observations):
            return [(o.legal[0], 0.0, 0.0) for o in observations]

    seeds = range(50)
    insured = rollouts(AlwaysStand(), obs, seeds, INSURE)
    declined = rollouts(AlwaysStand(), obs, seeds, DECLINE)
    assert {a - b for a, b in zip(insured, declined, strict=True)} == {-0.5, 1.0}
