from copy import deepcopy
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import torch

from experiments import mahjong_ppo as train
from experiments import mahjong_recipe as recipe
from experiments.mahjong_aux_replay import AuxiliaryReplay, Example, expand, narrow
from experiments.mahjong_curriculum import DEFENSE, defense_table, stage, swap_suits
from experiments.mahjong_parallel import ParallelTables, merge
from play.mahjong.table import Table
from vlm_rl.envs.mahjong.policy import MahjongPolicy
from vlm_rl.envs.mahjong.shape import distance
from vlm_rl.hl_gauss import HistogramValue
from vlm_rl.rollout import PolicyStep, Rollout


@pytest.fixture(autouse=True)
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        yield
    torch.set_num_threads(old)


def test_histogram_kernel_and_detached_targets():
    head = HistogramValue(8, limit=1.92, bins=193)
    targets = torch.tensor([-100.0, -1.92, 0.0, 1.92, 100.0], requires_grad=True)
    p = head.targets(targets)
    torch.testing.assert_close(p.sum(-1), torch.ones(5))
    torch.testing.assert_close(p[0], p[1])
    torch.testing.assert_close(p[3], p[4])
    torch.testing.assert_close(p[2], p[2].flip(-1), atol=2e-6, rtol=1e-4)
    assert p.argmax(-1).tolist() == [0, 0, 96, 192, 192]
    bias = torch.zeros((5, 1), requires_grad=True)
    value, logits = head(torch.zeros((5, 8)), bias)
    assert value.shape == (5,) and logits.shape == (5, 193)
    head.loss(logits, targets).backward()
    assert targets.grad is None and bias.grad.abs().max() > 0


def test_histogram_keeps_actor_and_gae_per_trajectory(monkeypatch):
    torch.manual_seed(9)
    base = MahjongPolicy(16, 2)
    torch.manual_seed(9)
    p = MahjongPolicy(16, 2, value_head="hlgauss")
    o = p.encode(Table((), 42).observation)
    torch.testing.assert_close(base.action_logits([o]), p.action_logits([o]))

    def step(r):
        return PolicyStep(o, 0, r, -2.0, 0.0)

    paths = [
        Rollout((step(0), step(1)), 0.0, True, False),
        Rollout((step(-1),), 0.0, True, False),
    ]
    clipped = train.ppo.clipped_terms

    def verify(*args):
        actor = torch.tensor([0.0, 1.0, -1.0])
        torch.testing.assert_close(
            args[4].sort().values, (actor / actor.std(unbiased=False)).sort().values
        )
        torch.testing.assert_close(
            args[5].sort().values, torch.tensor([-1.0, 0.9, 1.0])
        )
        return clipped(*args)

    monkeypatch.setattr(train.ppo, "clipped_terms", verify)
    stats = train.minibatch_update(
        p, torch.optim.Adam(p.parameters()), paths, 2, 4, 0.0, value_lambda=0.9
    )
    assert stats["critic"] > 0 and stats["value_clip_fraction"] == 0


def test_packed_replay_round_trip_and_overflow():
    p = MahjongPolicy(16, 2)
    obs = p.encode(Table((), 7).observation)
    buf = AuxiliaryReplay(2, 31, compact=True)
    for i in (0, 1, 2):
        buf.add(Example(obs, None, np.full((len(obs.choices), 2), i, np.int8)))
    assert len(buf.rows[0]) < obs.tokens.nbytes + obs.choices.nbytes
    stream = BytesIO()
    torch.save(buf.state_dict(), stream)
    stream.seek(0)
    other = AuxiliaryReplay.restore(torch.load(stream, weights_only=True))
    assert other.cursor == buf.cursor and other.rows == buf.rows
    np.testing.assert_array_equal(other.probabilities(), buf.probabilities())
    torch.testing.assert_close(p._inputs([obs]), p._inputs([expand(other.rows[0]).obs]))
    with pytest.raises(OverflowError):
        narrow(replace(obs, tokens=obs.tokens + 256))


def test_cpu_shards_preserve_live_observations_labels_and_legal_actions():
    p = MahjongPolicy(16, 2, opponent_aux=True)
    old = deepcopy(p).eval().requires_grad_(False)
    kwargs = {"start": "tenpai", "rival": old, "compact": True, "round_rewards": True}
    labels, parallel = {}, {}
    normal, stats = train.play(p, range(2), supervision=labels, **kwargs)
    with ParallelTables(p, 2) as pool:
        paths, counts = pool.collect(p, range(2), supervision=parallel, **kwargs)
    assert len(normal) == len(paths) == 6
    assert counts == stats

    def signatures(batch, targets):
        return sorted(
            tuple(
                (
                    s.action,
                    s.reward,
                    targets[id(s.obs)].tobytes() if id(s.obs) in targets else None,
                )
                for s in path.steps
            )
            for path in batch
        )

    assert labels and signatures(paths, parallel) == signatures(normal, labels)
    assert {id(s.obs) for path in paths for s in path.steps}.issuperset(parallel)


def test_weighted_parallel_counts():
    stats = merge(
        [
            {
                "forecast_samples": 1,
                "forecast_win_rate": 1,
                "seat_rounds": 4,
                "matches": 1,
                "wins": 1,
            },
            {
                "forecast_samples": 3,
                "forecast_win_rate": 0,
                "seat_rounds": 6,
                "matches": 1,
                "wins": 1,
            },
        ]
    )
    assert stats["forecast_win_rate"] == 0.25 and stats["win_rate"] == 0.2


@pytest.mark.parametrize("seed", range(12))
def test_defense_uses_real_riichi_with_no_double_and_legal_wall(seed):
    t, name = defense_table(seed, 169, swap=seed >= 6)
    assert name == DEFENSE[seed % 6]
    assert sorted(t._state.game.mahjong_tiles) == list(range(136))
    player = t.board.players[t.dealer]
    assert player.is_reached and player.is_ippatsu and not player.is_double_reached
    assert (
        len(t.observation.history) == 5 and t.observation.history[-1].kind == "riichi"
    )
    if name in ("leader", "last"):
        assert t.round == 7 and t.scores()[0] == (max if name == "leader" else min)(
            t.scores()
        )
    if name in ("three_away", "mangan"):
        hand = t.board.players[1].hand[:13]
        shanten = distance(np.bincount(np.array(hand) // 4, minlength=34))[0]
        assert shanten == (3 if name == "three_away" else 0)


def test_symmetry_and_schedule():
    wall = list(range(136))
    swap_suits(wall)
    assert wall[16] == 52 and wall[52] == 16 and wall[72:] == list(range(72, 136))
    swap_suits(wall)
    assert wall == list(range(136))
    assert [train.schedule(0.03, 0.005, i, 3) for i in (1, 2, 3)] == pytest.approx(
        [0.03, 0.0175, 0.005]
    )
    assert stage(3, 128, version="v3") == "defense"
    assert all(stage(i, 128, version="v3") == "normal" for i in range(81, 129))


def test_recipes_and_frozen_history():
    model = "public_players_forecast_critic"
    configs = []
    for op in recipe.EXPERIMENTS:
        grp = "grp.pt" if op in recipe.GRP_EXPERIMENTS else None
        cmd = recipe.command(model, "train", experiment=op, grp_checkpoint=grp)
        _, args = train.parse_args(cmd[4:])
        configs.append(train.training_config(args))
    assert len({x["out"] for x in configs}) == len(configs)
    assert [x["width"] for x in configs] == [
        {"A": 32, "WS": 128, "WT": 128, "WU": 128}.get(name, 96)
        for name in recipe.EXPERIMENTS
    ]
    for a, b, keys in zip(
        configs[:-1],
        configs[1:],
        [
            "width",
            "value_head",
            "gae_lambda value_lambda",
            "curriculum_version",
            "league_size",
            "suit_swap",
            "layers public_layers critic_layers",
            "tile_safety",
            "branches_per_match branch_repeats branch_weight",
            "separate_public",
            "opponent_yaku",
            "grp_checkpoint",
            "grp_branches",
            "rank_only",
            "rank_forecast",
            "endgame_drills",
            "tile_context",
            "yaku_widths discard_context call_routes opponent_tiles grp_checkpoint self_grp rank_utility decision_drills rank_targets",
            "defense_targets extended_plans",
            "grouped_responses",
            "call_head",
            "call_head action_critic q_weight situational_drills",
            "q_weight",
            "q_weight mirror_towers",
            "rank_changes",
            "table_context generated_calls prism_selection drill_batch expanded_drills updates paired_wall_from tempo_from defense_prism_from",
            "tile_heads",
            "pooled_value",
            "no_prediction_bias",
            "independent_hand tactics_prism_from rare_prism_from",
            "normal_only_predictors practice_from_matches",
            "wait_profiles yaku_extra",
            "opponent_shanten",
            "opponent_shanten turn_forecasts review_contrasts rare_yaku_weight",
            "direct_yaku final_read hand_observer_width local_supervision river_context",
            "whole_waits",
            "action_payments",
            "opponent_history",
            "score_routes face_memory hand_table compact_waits hand_melds table_details table_self table_reads draw_recovery",
            "width calculated_hand token_roles direct_yaku final_read hand_observer_width hand_table table_fusion table_reads table_self",
            "review_predictor_errors",
            "decision_tokens ron_distribution reader_layers reader_ffn wu_arch rank_utility",
            (
                "decision_tokens ron_distribution reader_layers reader_ffn wu_arch rank_utility "
                "width calculated_hand token_roles review_predictor_errors score_routes face_memory compact_waits hand_melds table_details table_fusion draw_recovery opponent_history final_read local_supervision river_context "
                "whole_waits action_payments call_head action_critic q_weight situational_drills "
                "mirror_towers rank_changes tile_heads pooled_value no_prediction_bias independent_hand "
                "wait_profiles yaku_extra turn_forecasts review_contrasts rare_yaku_weight "
                "tactics_prism_from rare_prism_from normal_only_predictors practice_from_matches "
                "table_context generated_calls prism_selection drill_batch expanded_drills updates "
                "paired_wall_from tempo_from defense_prism_from"
            ),
        ],
        strict=True,
    ):
        assert {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)} == {
            "out",
            *keys.split(),
        }
    # The original WU recipe remains distinct from the FTT launcher preset.
    wu = configs[recipe.EXPERIMENTS.index("WU")]
    assert wu["rank_utility"] == [30000, 15000, 0, -45000]
    for name in ("S", "WH", "WT", "X"):
        assert (
            configs[recipe.EXPERIMENTS.index(name)]["rank_utility"] == recipe.S_UTILITY
        )
    assert wu["reader_layers"] == 2 and wu["reader_ffn"] and wu["ron_distribution"]
    assert wu["wu_arch"]["predictor_width"] == wu["wu_arch"]["critic_width"] == 128
    assert train.history_checkpoint(args, 8) is None
    assert train.history_checkpoint(args, 9).name == "step-0008.pt"
    assert train.history_checkpoint(args, 32) == train.history_checkpoint(args, 32)
    assert int(train.history_checkpoint(args, 32).stem[5:]) < 32
