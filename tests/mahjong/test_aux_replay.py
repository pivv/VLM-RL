from copy import deepcopy
from dataclasses import fields
from io import BytesIO

import numpy as np
import pytest
import torch

from experiments.mahjong_aux_replay import AuxiliaryReplay, Example
from experiments.mahjong_ppo import minibatch_update, play
from vlm_rl.envs.mahjong import open_yaku, opponents
from vlm_rl.envs.mahjong.env import Choice
from vlm_rl.envs.mahjong.policy import MahjongPolicy, encode

from .test_open_yaku import pon_offer


@pytest.fixture(autouse=True)
def small_run():
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1337)
            yield
    finally:
        torch.set_num_threads(prev)


def test_rare_samples_and_inverse_weighting():
    t = pon_offer(31)
    obs = encode(t.observation)
    buf = AuxiliaryReplay(10, 7)
    assert not buf.rows
    buf.add(Example(obs, None, None))
    for i in range(10):
        labels = np.array([[-1, -1], [1, int(i == 9)]], np.int8)
        buf.add(Example(obs, None, labels))
    p = buf.probabilities()
    assert p[-1] == pytest.approx(0.3)
    assert p[:-1].sum() == pytest.approx(0.7)
    # Exact mixture proportions in a synthetic draw recover the uniform loss.
    logits = torch.tensor([[[0.0, 0.0], [1.0, 2.0]]]).repeat(10, 1, 1)
    original = open_yaku.losses(logits, [r.opened for r in buf.rows])
    sampled = open_yaku.losses(
        logits,
        [buf.rows[0].opened] * 7 + [buf.rows[-1].opened] * 3,
        weights=1 / (10 * p[[0] * 7 + [9] * 3]),
    )
    for k in original:
        torch.testing.assert_close(original[k], sampled[k])
    mask = np.full(opponents.TARGET_SHAPE, -1, np.int8)
    mask[0, 0] = 1
    pred = torch.zeros((1, *mask.shape), requires_grad=True)
    loss = opponents.losses(pred, [mask], weights=[0.1])
    assert loss["tenpai"].item() == pytest.approx(np.log(2))
    sum(loss.values()).backward()
    assert pred.grad.count_nonzero() == 1
    for _ in range(10):
        buf.add(Example(obs, None, buf.rows[0].opened))
    assert len(buf.rows) == 10 and "call_yaku" not in buf.strata


@pytest.mark.parametrize(
    ("structured", "architecture"),
    [
        (False, "shared"),
        (True, "shared"),
        (True, "opponent_attention"),
        (True, "public_players"),
        (True, "public_players_riichi"),
        (True, "public_players_calls"),
        (True, "public_players_hand"),
    ],
)
def test_predictor_only_update_and_deterministic_checkpoint(structured, architecture):
    attention = architecture != "shared"
    policy = MahjongPolicy(
        16,
        2 if attention else 1,
        architecture=architecture,
        opponent_history=attention,
        opponent_points=attention,
        action_tokens=attention,
        yaku_features=attention,
        hand_shape=True,
        opponent_aux=True,
        call_aux=True,
        structured_aux=structured,
    )
    optimizer = torch.optim.Adam(policy.parameters(), lr=0.001)
    labels = {}
    paths, _ = play(
        policy, [524], start="tenpai", round_rewards=True, supervision=labels
    )
    old_steps = [(s.log_prob, s.value, s.reward) for r in paths for s in r.steps]
    # Populate Adam momentum on every PPO component before the replay-only step.
    minibatch_update(
        policy,
        optimizer,
        paths,
        1,
        128,
        0.95,
        supervision=labels,
        aux_weight=0.1,
        call_weight=0.1,
    )
    buf = AuxiliaryReplay(137, 19)
    buf.collect(paths, labels)
    assert len(buf.rows) == 137
    assert [f.name for f in fields(buf.rows[0])] == ["obs", "defense", "opened"]
    labels.clear()
    checkpoint = BytesIO()
    torch.save(buf.state_dict(), checkpoint)
    checkpoint.seek(0)
    restored = AuxiliaryReplay.restore(torch.load(checkpoint, weights_only=True))
    assert buf.cursor == restored.cursor and (buf.strata == restored.strata).all()
    for a, b in zip(buf.rows, restored.rows, strict=True):
        for field in fields(a.obs):
            np.testing.assert_equal(
                getattr(a.obs, field.name), getattr(b.obs, field.name)
            )
        np.testing.assert_equal(a.defense, b.defense)
        np.testing.assert_equal(a.opened, b.opened)
    initial = deepcopy(policy.state_dict())
    clone, opt = deepcopy((policy, optimizer))
    rng = torch.get_rng_state()
    kwargs = {"steps": 3, "batch": 48, "aux_weight": 0.1, "call_weight": 0.1}
    logged = buf.update(policy, optimizer, **kwargs)
    assert logged == restored.update(clone, opt, **kwargs)
    assert torch.equal(rng, torch.get_rng_state())
    assert logged["replay_draws"] == 144 and logged["replay_size"] == 137
    if policy.public_players:
        assert logged["replay_public_tenpai"] > 0 and logged["replay_public_wait"] > 0
    if architecture == "public_players_calls":
        assert logged["replay_discard_call"] > 0
        assert not torch.equal(
            initial["opponents.calls.predict.0.weight"],
            policy.opponents.calls.predict[0].weight,
        )
    assert sum(v for k, v in logged.items() if k.startswith("sampled.")) == 144
    assert [
        (s.log_prob, s.value, s.reward) for r in paths for s in r.steps
    ] == old_steps
    touched = set()
    for k, p in policy.state_dict().items():
        assert torch.equal(p, clone.state_dict()[k])
        if not torch.equal(p, initial[k]):
            touched.add(k)
    if attention:
        assert not any(k.startswith("opponents.player.") for k in touched)
        assert "opponents.points.0.weight" in touched
    assert "opponents.ready_wait.weight" in touched
    assert "open_hand.predict.0.weight" in touched
    assert all(
        k.startswith(
            (
                "open_hand.predict.",
                "opponents.ready_wait.",
                "opponents.ron.",
                "opponents.points.",
                "opponents.calls.predict.",
                "opponents.player.",
                "opponents.wait_evidence.",
            )
        )
        for k in touched
    )


def test_later_target_only_for_executed_calls_without_immediate_yaku():
    pending = open_yaku.LaterYaku()
    pon = Choice("pon", (0, 1, 2))
    labels = np.array([[-1, -1, -1], [1, 0, -1], [1, 0, -1]], np.int8)
    pending.observe(pon, 1, labels)
    assert labels[:, 2].tolist() == [-1, 0, -1]
    unrelated = open_yaku.LaterYaku()
    unrelated.success()
    assert labels[1, 2] == 0
    pending.observe(Choice("discard", (8,)), 0, np.array([[1, 0, -1]]))
    assert labels[1, 2] == 0
    pending.observe(Choice("discard", (12,)), 0, np.array([[1, 1, -1]]))
    assert labels[1, 2] == 1 and not pending.pending
    immediate = np.array([[1, 1, -1]])
    pending.observe(pon, 0, immediate)
    assert immediate[0, 2] == -1 and not pending.pending


@pytest.mark.parametrize("face", [3, 31])
def test_call_inputs_do_not_use_hidden_hands_or_yaku_label(face):
    t = pon_offer(face)
    ob = t.observation
    policy = MahjongPolicy(16, 1, opponent_aux=True, call_aux=True, structured_aux=True)
    encoded = policy.encode(ob)
    truth = open_yaku.targets(t.board, ob, encoded)
    assert encoded.choices[1, 6] == truth[1, 0] == 1
    assert encoded.choices[1, 9] == (face == 31)
    for s in (0, 2, 3):
        t.board.players[s].hand = []
    t._state.game.mahjong_tiles[55:] = 0
    np.testing.assert_equal(policy.encode(ob).choices, encoded.choices)
    with pytest.raises(ValueError, match="encode calls"):
        policy._inputs([encode(ob)])
    # Structural readiness enters only the bias path, never the raw prediction.
    with torch.no_grad():
        policy.open_hand.bias.weight[0, 0] = 1
        x = policy._inputs([ob])
        before, v, pred = policy(x, call_predictions=True)
        x[2][0, 1, 6] = 0
        after, v2, pred2 = policy(x, call_predictions=True)
    torch.testing.assert_close(pred, pred2)
    torch.testing.assert_close(v, v2)
    assert (before - after)[0, 1].item() == pytest.approx(1)


def test_call_metrics_separate_unready_exhausted_and_conditional_yaku():
    from experiments.mahjong_decisions import call_probe

    examples = []
    for face, tail in (
        (31, None),
        (3, None),
        (31, [0, 2, 4, 7, 9, 12, 14, 16, 18, 22, 32]),
    ):
        t = pon_offer(face, tail)
        obs = t.observation
        labels = open_yaku.targets(t.board, obs, encode(obs))
        group = {1: "with_yaku", 0: "no_yaku", -1: "other"}[labels[1, 1]]
        examples.append((obs, labels[:, 1], "pon", group, labels[:, 0]))
    # A structurally ready candidate without a checkable yaku label.
    examples.append((examples[0][0], [-1, -1], "pon", "other", [-1, 1]))
    policy = MahjongPolicy(16, 1, opponent_aux=True, call_aux=True, structured_aux=True)
    stats = call_probe(policy.eval(), examples)
    assert stats["structural_checks"] == {"matched": 4, "total": 4}
    assert stats["learned_ready"]["positive"] == 3
    assert stats["joint_ready_yaku"]["candidates"] == 3
    assert stats["candidates"] == 2 and stats["positive"] == 1


def test_rotations_and_delayed_scoring_use_the_executed_call_only():
    from experiments.mahjong_aux_comparison import orders, predict_later, record

    assert len({order for i in range(6) for order in orders(i)}) == 24
    for seat in range(4):
        assert sorted(order[seat] for order in orders(0)) == list(range(4))
    policy = MahjongPolicy(16, 1, opponent_aux=True, call_aux=True, structured_aux=True)
    pending = open_yaku.LaterYaku()
    examples = []
    t = pon_offer(3)
    record(t, 0, pending, examples)
    record(pon_offer(31), 1, pending, examples)
    assert not examples
    record(t, 1, pending, examples)
    before, p = predict_later(policy, examples)
    pending.success()
    after, q = predict_later(policy, examples)
    assert before == [0] and after == [1]
    assert p == q


@torch.inference_mode()
def test_delayed_bias_ablation_is_local_to_the_call():
    from experiments.mahjong_decisions import direct_effects

    policy = MahjongPolicy(16, 1, opponent_aux=True, call_aux=True, structured_aux=True)
    policy.response[-1].weight.zero_()
    policy.response[-1].bias.fill_(-0.5)
    policy.open_hand.predict[-1].weight.zero_()
    policy.open_hand.predict[-1].bias.zero_()
    policy.open_hand.bias.weight[0, 2] = 4
    t = pon_offer(3)
    obs = t.observation
    t.play(1)
    effects = direct_effects(policy.eval(), [obs, t.observation])
    assert effects["later_only"]["pon"]["changed"] == 1
    assert effects["all_open"]["pon"]["changed"] == 1
    assert effects["yaku_only"]["pon"]["changed"] == 0
    assert "discard" not in effects["later_only"]
    assert policy.open_hand.bias.weight[0, 2] == 4
