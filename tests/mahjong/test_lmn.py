import hashlib
import json

import pytest
import torch

from experiments import mahjong_call_distance as calls
from experiments import mahjong_lmn as lmn
from experiments import mahjong_ppo as train
from experiments.mahjong_wind_probe import wind_offer
from play.mahjong.table import Table
from vlm_rl.rollout import PolicyStep, Rollout

from .test_hand_forecast import model
from .test_rules import physical


def test_same_initial_policy_and_frozen_grp_required(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    lmn.OUT.mkdir(parents=True)
    lmn.GRP.write_bytes(b"identical")
    for name in "LMN":
        out = lmn.folder(name)
        out.mkdir()
        cmd = lmn.recipe.command(
            lmn.ARCH,
            "train",
            experiment=name,
            grp_checkpoint=lmn.GRP if name != "L" else None,
        )
        cfg = train.training_config(train.parse_args(cmd[4:])[1])
        if name != "L":
            cfg["grp_sha256"] = hashlib.sha256(lmn.GRP.read_bytes()).hexdigest()
        initial = {"config": cfg, "policy": {"test": torch.ones(1)}}
        torch.save(initial, lmn.checkpoint(name, 0))
        lmn.verify(name)
    initial["policy"]["test"].zero_()
    torch.save(initial, lmn.checkpoint("N", 0))
    with pytest.raises(ValueError, match="initial weights"):
        lmn.verify("N")
    lmn.GRP.write_bytes(b"changed")
    with pytest.raises(ValueError, match="recipe"):
        lmn.verify("M")


def test_incomplete_log_cannot_train_grp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    lmn.folder("L").mkdir(parents=True)
    row = {"kind": "self_play", "matches": 8, "iteration": 1, "start": "normal"}
    (lmn.folder("L") / "metrics.jsonl").write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="incomplete"):
        lmn.fit_grp()


def test_call_distance_and_masking_do_not_change_actor():
    p = model("forecast_critic")
    own = wind_offer(1111, 1, 28).observation
    guest = wind_offer(1111, 1, 29).observation
    assert calls.exchange_distance(own, own.choices[1]) == 0
    assert calls.exchange_distance(guest, guest.choices[1]) >= 1
    with torch.no_grad():
        inputs = [p.encode(o) for o in (own, guest)]
        original = p.action_logits(inputs)
        ablated = calls.ablate_yaku(p, inputs)
        assert set(ablated) == {"routes", "bias", "both"}
        assert not torch.equal(ablated["routes"], original.softmax(-1))
        torch.testing.assert_close(p.action_logits(inputs), original)


def paired_ron(face):
    """South 3, seat 0 can deal the same mangan to first or third place."""

    def arrange(wall, rng):
        mine = [20, 11, 1, 2, 5, 6, 7, 8, 12, 13, 15, 22, 26]
        leader = [32, 32, 32, 0, 1, 2, 9, 10, 11, 18, 19, 31, 31]
        dealer = [0, 3, 7, 8, 14, 16, 17, 23, 25, 26, 28, 30, 33]
        third = [33, 33, 33, 0, 1, 2, 18, 19, 20, 9, 10, 28, 28]
        start = physical([3, *mine, *leader, *dealer, *third, 30, 29, 27])
        wall[:] = start + [t for t in wall if t not in start]

    class SouthThree(Table):
        def deal(self):
            self.board.current_round = 6
            self.board.oya = 2
            self.board.player_scores[:] = [300, 400, 100, 200]
            super().deal()

    table = SouthThree((), 999, 169, wall_transform=arrange)

    def discard(tile):
        return next(
            i
            for i, c in enumerate(table.choices)
            if c.kind == "discard" and c.tiles[0] == tile
        )

    while table.turn != 0 or table.choices[0].kind == "pass":
        table.play(
            0
            if table.choices[0].kind == "pass"
            else discard(table.observation.hand[-1])
        )
    obs = table.observation
    action = discard(next(x for x in obs.hand if x // 4 == face))
    table.play(action)
    while table.phase == "play":
        assert table.choices[0].kind == "pass"
        table.play(next((i for i, c in enumerate(table.choices) if c.kind == "ron"), 0))
    assert table.result["next_round"] == 7 and table.result["delta"][0] == -8000
    return obs, action, table.scores()


def test_equal_deal_ins_change_actor_update_only_when_rank_change_paid_early():
    obs, actions, boards = zip(paired_ron(20), paired_ron(11), strict=True)
    assert obs[0] == obs[1]
    assert boards == ([22000, 48000, 10000, 20000], [22000, 40000, 10000, 28000])
    for shaped in (False, True):
        p = model(
            "forecast_critic",
            separate_public=True,
            opponent_yaku=True,
            value_head="hlgauss",
        )
        inputs = [p.encode(o) for o in obs]
        with torch.no_grad():
            logits, values = p(p._inputs(inputs))[:2]
            logp = logits.log_softmax(-1)
            torch.testing.assert_close(values[0], values[1])
            # Share the exact same baseline to avoid normalizing roundoff in this two-row test.
        paths = []
        for i, action in enumerate(actions):
            steps = [
                PolicyStep(
                    inputs[i], action, 0.0, logp[i, action].item(), values[0].item()
                )
            ]
            # Fixed bonus change for the second deal-in isolates the PPO channel.
            train.credit_round(
                steps, -8000, None, bonus_delta=-10000 if shaped and i else 0
            )
            paths.append(Rollout(tuple(steps), 0.0, False, True))
        before = p.discard.weight.detach().clone()
        train.minibatch_update(
            p,
            torch.optim.SGD(p.parameters(), lr=0.01),
            paths,
            1,
            2,
            0.8,
            value_lambda=0.95,
            entropy_coef=0,
        )
        assert torch.equal(before, p.discard.weight) == (not shaped)
        if shaped:
            after = p.action_logits(inputs).log_softmax(-1)
            assert (
                after[0, actions[0]] - after[0, actions[1]]
                > logp[0, actions[0]] - logp[0, actions[1]]
            )
