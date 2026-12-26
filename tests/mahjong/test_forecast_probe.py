import pytest
import torch

from experiments.mahjong_forecast_probe import MODES, ablate, measure, without_estimates
from vlm_rl.envs.mahjong import hand_forecast as hf

from .test_hand_forecast import model, views


def test_estimate_mask_preserves_exact_readiness_and_waits():
    raw = torch.ones((2, 3, hf.GROSS + 1))
    raw[1, :, hf.TIME.start] = 0
    masked = without_estimates(raw, True, True)
    assert masked[0, :, hf.WAIT].all()
    assert masked[0, :, hf.TIME.start].all()
    assert not masked[1].any()
    assert not masked[..., hf.MATCH].any()
    assert not masked[..., hf.WIN].any()
    assert raw[..., hf.WIN].all()
    assert without_estimates(raw, True, False)[..., hf.MATCH].all()
    other = without_estimates(raw, False, True)
    assert other[..., hf.WIN].all() and not other[..., hf.MATCH].any()


@torch.inference_mode()
def test_ablation_restores_policy_and_keeps_legal_set():
    p = model("forecast_critic").eval()
    obs = views()
    x = p._inputs(obs)
    baseline = p(x)
    for mode in MODES:
        with ablate(p, mode, x):
            logits, v = p(x)
            assert torch.equal(logits.isfinite(), baseline[0].isfinite())
            assert torch.isfinite(v).all()
            if mode == "critic_events":
                torch.testing.assert_close(logits, baseline[0])
        torch.testing.assert_close(p(x), baseline, atol=0, rtol=0)
    with pytest.raises(RuntimeError, match="stop"), ablate(p, "both_and_seats", x):
        raise RuntimeError("stop")
    torch.testing.assert_close(p(x), baseline, atol=0, rtol=0)
    data = measure(p, [("case", o) for o in obs])
    assert data["critic_events"]["all"]["mean_tv"] == 0
    assert data["both"]["all"]["n"] == len(obs)


def test_probe_must_not_modify_a_training_policy():
    p = model("forecast_critic")
    with pytest.raises(ValueError, match="inference"), ablate(p, "both", None):
        pass
