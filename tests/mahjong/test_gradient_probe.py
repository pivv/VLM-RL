from copy import deepcopy

import pytest
import torch

from experiments.mahjong_gradient_probe import TASKS, gradient_rows, summarize
from experiments.mahjong_ppo import minibatch_update, play
from vlm_rl import ppo
from vlm_rl.envs.mahjong.policy import MahjongPolicy


def test_zero_gradient_has_no_direction():
    stats = summarize([torch.tensor([[1, 0], [-2, 0], [0, 2], [0, 0]])])
    assert stats["actor_critic"]["median_cos"] == -1
    assert stats["actor_opponents"]["negative_fraction"] == 0
    assert "actor_open" not in stats


@pytest.mark.parametrize("structured", [False, True])
def test_gradients_sum_to_optimizer_input_without_modifying_parameters(structured):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        policy = MahjongPolicy(
            16,
            1,
            hand_shape=True,
            opponent_aux=True,
            call_aux=True,
            structured_aux=structured,
        ).eval()
        labels = {}
        paths, _ = play(
            policy, [594], start="tenpai", round_rewards=True, supervision=labels
        )
        original = deepcopy(policy.state_dict())
        n = sum(len(path.steps) for path in paths)
        cfg = ppo.PPO(gamma=1.0, gae_lambda=0.95)
        train = {"minibatch": n, "opponent_aux": 0.1, "call_aux": 0.1}
        params = list(policy.encoder.parameters())
        rng = torch.Generator().set_state(torch.get_rng_state())
        [(count, g)] = gradient_rows(policy, paths, labels, params, rng, cfg, train)
        assert count == n and g.shape[0] == len(TASKS)
        assert all(p.grad is None for p in policy.parameters())
        for k, p in policy.state_dict().items():
            assert torch.equal(p, original[k])
        # Capture the unclipped gradient used by the actual PPO implementation.
        observed = {}
        for i, p in enumerate(params):

            def capture(grad, i=i):
                observed[i] = grad.clone()

            p.register_hook(capture)
        minibatch_update(
            policy,
            torch.optim.SGD(policy.parameters(), lr=0),
            paths,
            1,
            n,
            cfg.gae_lambda,
            supervision=labels,
            aux_weight=0.1,
            call_weight=0.1,
        )
        combined = torch.cat([observed[i].flatten() for i in range(len(params))])
        torch.testing.assert_close(g.sum(0), combined, atol=1e-6, rtol=1e-4)
