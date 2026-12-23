"""Single-process inference port of japanese-mahjong-ai's mahjong_player.py.

The original MCTSDeepAIPlayer uses a PUCT search at the current decision
with model-based continuations. Later decisions use fixed rollout policies.
The benchmark supplies the time/visit budget in get_action_prob.
"""

from copy import deepcopy

import numpy as np
import torch
import torch.nn.functional as F

from vlm_rl.envs.mahjong import MahjongGame
from vlm_rl.envs.mahjong.constants import NUM_PLAYER, NUM_TILE_TYPE

from .player import BaseMahjongPlayer, SimpleDeepAIPlayer


class VirtualMahjongPlayer(BaseMahjongPlayer):
    def __init__(self):
        super().__init__()

    def set_virtual_params(
        self,
        iplayer,
        prob_tenpai_all,
        probs_waiting_all,
        ypred_score_all,
        prob_next_use_call_all,
        probs_next_call_type_all,
        probs_next_thrown_all,
        probs_chied,
        probs_poned,  # my info
        safe_tile_types_all,
        remain_tile_type_nums,
    ):  # TODO: more info about opponent meld
        self.my_player = iplayer
        self.prob_tenpai_all = prob_tenpai_all
        self.probs_waiting_all = probs_waiting_all
        self.ypred_score_all = ypred_score_all
        self.prob_next_use_call_all = prob_next_use_call_all
        self.probs_next_call_type_all = probs_next_call_type_all
        self.probs_next_thrown_all = probs_next_thrown_all
        self.probs_chied = probs_chied
        self.probs_poned = probs_poned
        self.safe_tile_types_all = safe_tile_types_all
        self.remain_tile_type_nums = remain_tile_type_nums

    def play_reach_and_defg(
        self, iplayer, mahjong_board, event
    ):  # Virtual player cannot declare reach.
        event_defg = self.play_defg(iplayer, mahjong_board, event)[0]
        return [event_defg]

    def play_reach(self, iplayer, mahjong_board):
        raise NotImplementedError("Virtual player cannot declare reach.")

    def play_defg(self, iplayer, mahjong_board, event):
        assert iplayer != self.my_player
        thresh_tenpai = 0.6
        risk_value = 0.4
        thresh_score = 1.2
        thresh_use_call = 0.095
        thresh_call_type = 0.08
        if mahjong_board.players[iplayer].is_reached:  # should tsumo-giri
            thrown_tile = mahjong_board.agari_tile
            return [("defg", iplayer, thrown_tile, True)]
        probs_next_thrown = np.copy(
            self.probs_next_thrown_all[(iplayer - self.my_player) % NUM_PLAYER]
        )
        probs_next_thrown[self.remain_tile_type_nums == 0] = 0.0
        for j in range(3):
            jplayer = (iplayer + 1 + j) % NUM_PLAYER
            if self.prob_tenpai_all[(jplayer - self.my_player) % NUM_PLAYER] > thresh_tenpai:
                risk_block = (
                    self.probs_waiting_all[(jplayer - self.my_player) % NUM_PLAYER]
                    * np.exp(
                        self.ypred_score_all[(jplayer - self.my_player) % NUM_PLAYER] + risk_value
                    )
                    / 4.0
                    >= thresh_score
                )
                probs_next_thrown[risk_block] = 0.0
            if (
                self.prob_next_use_call_all[(jplayer - self.my_player) % NUM_PLAYER]
                > thresh_use_call
            ):
                risk_block = (
                    self.probs_next_call_type_all[(jplayer - self.my_player) % NUM_PLAYER, 21:]
                    >= thresh_call_type
                )
                probs_next_thrown[risk_block] = 0.0
        if np.sum(probs_next_thrown) == 0:
            # Risk filters eliminated all candidates. Still exclude exhausted tiles.
            probs_next_thrown = np.copy(
                self.probs_next_thrown_all[(iplayer - self.my_player) % NUM_PLAYER]
            )
            probs_next_thrown[self.remain_tile_type_nums <= 0] = 0.0
            if not probs_next_thrown.any():
                probs_next_thrown = self.remain_tile_type_nums.astype(float)
        probs_next_thrown = probs_next_thrown / np.sum(probs_next_thrown)
        thrown_tile = np.random.choice(NUM_TILE_TYPE, p=probs_next_thrown) * 4 + 1  # No aka
        return [("defg", iplayer, thrown_tile, mahjong_board.players[iplayer].last_tsumo_giri)]

    def play_tsumo(self, iplayer, mahjong_board, event):
        thresh_tenpai = 0.5
        penalty_value = 1.0
        assert iplayer != self.my_player
        probs_waiting = np.copy(self.probs_waiting_all[(iplayer - self.my_player) % NUM_PLAYER])
        safe_tile_types = self.safe_tile_types_all[(iplayer - self.my_player) % NUM_PLAYER]
        probs_waiting[safe_tile_types == 1] = 0.0
        prob_tenpai = self.prob_tenpai_all[(iplayer - self.my_player) % NUM_PLAYER]
        ypred_score = self.ypred_score_all[(iplayer - self.my_player) % NUM_PLAYER]
        risk_value = 0.4
        agari_tile_type = mahjong_board.agari_tile // 4
        if prob_tenpai > thresh_tenpai:
            do_tsumo = int(
                np.random.random_sample() < probs_waiting[agari_tile_type] * penalty_value
            )
        else:
            do_tsumo = int(
                np.random.random_sample()
                < prob_tenpai * probs_waiting[agari_tile_type] * penalty_value
            )
        if do_tsumo == 1:
            assert event[-1][1] == "tsumo"
            basic_score = np.exp(ypred_score[agari_tile_type] + risk_value) / 4.0
            more_value = 0
            if mahjong_board.check_player_is_menzen(iplayer):  # menzen tsumo
                more_value += 1
            if mahjong_board.players[iplayer].is_ippatsu:  # ippatsu
                more_value += 1
            if more_value > 0:
                if basic_score < 20.0 and 2.0 ** (more_value) * basic_score < 20.0:
                    basic_score = 2.0 ** (more_value) * basic_score
                elif basic_score < 20.0 and 2.0 ** (more_value) * basic_score >= 20.0:
                    basic_score = 20.0
                elif basic_score >= 20.0 and basic_score < 30.0 and more_value >= 2:
                    basic_score = 30.0
                elif basic_score >= 30.0 and basic_score < 40.0 and more_value >= 2:
                    basic_score = 40.0
            event = ("agari", iplayer, (iplayer, basic_score, None, None, None, None))
            return [event]
        else:
            return []

    def play_ron(self, iplayer, mahjong_board, event):
        assert iplayer != self.my_player
        agari_from_who = event[-1][0]
        thresh_tenpai = 0.5
        penalty_value = 2.0
        if agari_from_who != self.my_player:  # no ron from other in simulation
            penalty_value = 1.0
        probs_waiting = np.copy(self.probs_waiting_all[(iplayer - self.my_player) % NUM_PLAYER])
        safe_tile_types = self.safe_tile_types_all[(iplayer - self.my_player) % NUM_PLAYER]
        probs_waiting[safe_tile_types == 1] = 0.0
        prob_tenpai = self.prob_tenpai_all[(iplayer - self.my_player) % NUM_PLAYER]
        ypred_score = self.ypred_score_all[(iplayer - self.my_player) % NUM_PLAYER]
        risk_value = 0.4
        agari_tile_type = mahjong_board.agari_tile // 4
        if prob_tenpai > thresh_tenpai:
            do_ron = int(np.random.random_sample() < probs_waiting[agari_tile_type] * penalty_value)
        else:
            do_ron = int(
                np.random.random_sample()
                < prob_tenpai * probs_waiting[agari_tile_type] * penalty_value
            )
        if do_ron == 1:
            assert event[-1][1] in ["ron", "chakan"]
            basic_score = np.exp(ypred_score[agari_tile_type] + risk_value) / 4.0
            more_value = 0
            if event[-1][1] == "chakan":  # chakan
                more_value += 1
            if mahjong_board.players[iplayer].is_ippatsu:  # ippatsu
                more_value += 1
            if more_value > 0:
                if basic_score < 20.0 and 2.0 ** (more_value) * basic_score < 20.0:
                    basic_score = 2.0 ** (more_value) * basic_score
                elif basic_score < 20.0 and 2.0 ** (more_value) * basic_score >= 20.0:
                    basic_score = 20.0
                elif basic_score >= 20.0 and basic_score < 30.0 and more_value >= 2:
                    basic_score = 30.0
                elif basic_score >= 30.0 and basic_score < 40.0 and more_value >= 2:
                    basic_score = 40.0
            event = ("agari", iplayer, (agari_from_who, basic_score, None, None, None, None))
            return [event]
        else:
            return []

    def play_chi(self, iplayer, mahjong_board, event):
        assert iplayer == (self.my_player + 1) % NUM_PLAYER
        assert not mahjong_board.players[iplayer].is_reached
        meld_from_who = event[-1][0]
        assert meld_from_who == self.my_player
        penalty_value = 3.0
        thrown_tile = event[-1][1]
        base = thrown_tile // 4
        if base >= 27:
            return []
        prob_chied = -np.inf
        meld_called = -1
        if (
            base % 9 <= 6
            and self.remain_tile_type_nums[base + 1] > 0
            and self.remain_tile_type_nums[base + 2] > 0
            and self.probs_chied[0] > prob_chied
        ):
            prob_chied = self.probs_chied[0]
            meld_called = 0
        if (
            base % 9 >= 2
            and self.remain_tile_type_nums[base - 1] > 0
            and self.remain_tile_type_nums[base - 2] > 0
            and self.probs_chied[2] > prob_chied
        ):
            prob_chied = self.probs_chied[2]
            meld_called = 2
        if (
            (1 <= base % 9 <= 7)
            and self.remain_tile_type_nums[base - 1] > 0
            and self.remain_tile_type_nums[base + 1] > 0
            and self.probs_chied[1] > prob_chied
        ):
            prob_chied = self.probs_chied[1]
            meld_called = 1
        if meld_called == -1:
            return []
        do_chi = int(np.random.random_sample() < prob_chied * penalty_value)
        if do_chi == 0:
            return []
        else:
            if meld_called == 0:
                meld_tiles = [thrown_tile, (base + 1) * 4 + 1, (base + 2) * 4 + 1]
            elif meld_called == 1:
                meld_tiles = [(base - 1) * 4 + 1, thrown_tile, (base + 1) * 4 + 1]
            else:
                assert meld_called == 2
                meld_tiles = [(base - 2) * 4 + 1, (base - 1) * 4 + 1, thrown_tile]
            chi_available = (meld_from_who, meld_called, meld_tiles)
            return [("n", "chi", iplayer, chi_available)]

    def play_pon(self, iplayer, mahjong_board, event):
        assert iplayer != self.my_player
        assert not mahjong_board.players[iplayer].is_reached
        prob_poned = self.probs_poned[(iplayer - self.my_player - 1) % NUM_PLAYER]
        meld_from_who = event[-1][0]
        assert meld_from_who == self.my_player
        penalty_value = 3.0
        thrown_tile = event[-1][1]
        base = thrown_tile // 4
        if self.remain_tile_type_nums[base] < 2:  # cannot declare pon
            return []
        do_pon = int(np.random.random_sample() < prob_poned * penalty_value)
        if do_pon == 0:
            return []
        else:
            meld_called = 0
            meld_tiles = [thrown_tile, base * 4 + 1, base * 4 + 1]
            pon_available = (meld_from_who, meld_called, meld_tiles)
            return [("n", "pon", iplayer, pon_available)]

    def play_daiminkan(self, iplayer, mahjong_board, event):
        raise NotImplementedError("Virtual player cannot declare daiminkan.")

    def play_chakan(self, iplayer, mahjong_board, event):
        raise NotImplementedError("Virtual player cannot declare chakan.")

    def play_ankan(self, iplayer, mahjong_board, event):
        raise NotImplementedError("Virtual player cannot declare ankan.")

    def play_yao9(self, iplayer, mahjong_board, event):
        raise NotImplementedError("Virtual player cannot declare yao9.")


class LegacyRollouts(BaseMahjongPlayer):
    def __init__(self, models):
        super().__init__(do_meld=True)
        self.netHand, self.netThrown0, self.netThrown1, self.netRank = models
        self.device = next(self.netHand.parameters()).device
        self.sub_player = SimpleDeepAIPlayer(self.device, *models[:3], is_greedy=True, do_meld=True)
        self.max_defg_count = 3
        self.is_greedy = True

    def reset_local_variables(self):
        self.sub_player.reset_local_variables()

    def get_action_prob(self, iplayer, mahjong_board, events, probs):
        raise NotImplementedError

    def rollout_inputs(self):
        thrown_feature_batch = self.sub_player.thrown_feature_batch
        safe_tile_types_all = self.sub_player.safe_tile_types_all.numpy()
        prob_tenpai_all = self.sub_player.prob_tenpai_all.numpy()
        probs_waiting_all = self.sub_player.probs_waiting_all.numpy()
        ypred_score_all = self.sub_player.ypred_score_all.numpy()
        ypred_mean_score_all = self.sub_player.ypred_mean_score_all.numpy()
        ypred_my_hand_all = self.sub_player.ypred_my_hand_all.numpy()
        prob_next_use_call_all = self.sub_player.prob_next_use_call_all.numpy()
        probs_next_call_type_all = self.sub_player.probs_next_call_type_all.numpy()
        probs_next_thrown_all = self.sub_player.probs_next_thrown_all.numpy()
        prob_win_tsumo_all = self.sub_player.prob_win_tsumo_all.numpy()
        prob_win_ron_all = self.sub_player.prob_win_ron_all.numpy()
        prob_lose_all = self.sub_player.prob_lose_all.numpy()
        probs_chied = self.sub_player.probs_chied.numpy()
        probs_poned = self.sub_player.probs_poned.numpy()

        return (
            thrown_feature_batch,
            safe_tile_types_all,
            prob_tenpai_all,
            probs_waiting_all,
            ypred_score_all,
            ypred_mean_score_all,
            ypred_my_hand_all,
            prob_next_use_call_all,
            probs_next_call_type_all,
            probs_next_thrown_all,
            prob_win_tsumo_all,
            prob_win_ron_all,
            prob_lose_all,
            probs_chied,
            probs_poned,
        )

    def virtual_compete(
        self,
        iplayer,
        mahjong_board,
        events,
        netHand,
        netThrown0,
        netThrown1,
        netRank,
        sub_player_infos,
        seed,
    ):
        device = self.device

        temp_netRank = netRank
        temp_sub_player = SimpleDeepAIPlayer(
            device, netHand, netThrown0, netThrown1, is_greedy=True, do_meld=True
        )

        rank_value = np.array([0.7, 0.3, 0.0, -1.0])

        virtual_mahjong_game = MahjongGame(
            mahjong_board.game_type, "virtual_play", seed=seed, rules=mahjong_board.rules.name
        )
        virtual_mahjong_board = deepcopy(
            mahjong_board, {id(mahjong_board.rng): virtual_mahjong_game.rng}
        )
        virtual_mahjong_board.blind_board(iplayer, play_mode="virtual_play")

        max_defg_count = self.max_defg_count

        (
            thrown_feature_batch,
            safe_tile_types_all,
            prob_tenpai_all,
            probs_waiting_all,
            ypred_score_all,
            ypred_mean_score_all,
            ypred_my_hand_all,
            prob_next_use_call_all,
            probs_next_call_type_all,
            probs_next_thrown_all,
            prob_win_tsumo_all,
            prob_win_ron_all,
            prob_lose_all,
            probs_chied,
            probs_poned,
        ) = sub_player_infos

        temp_sub_player.thrown_feature_batch = thrown_feature_batch.to(device)

        temp_virtual_player = VirtualMahjongPlayer()

        probs_chied_one = None
        probs_poned_one = None

        defg_count = 0
        if events[-1][0] == "defg":
            defg_count += 1
            last_thrown_index = virtual_mahjong_board.players[iplayer].hand.index(events[-1][2])
            probs_chied_one = probs_chied[last_thrown_index]
            probs_poned_one = probs_poned[last_thrown_index]

        remain_tile_type_nums = np.array(virtual_mahjong_board.acquire_remain_info(iplayer))
        virtual_mahjong_game.set_virtual_params(
            iplayer, remain_tile_type_nums, prob_tenpai_all, ypred_my_hand_all
        )
        current_player, virtual_mahjong_board, event = virtual_mahjong_game.get_next_state(
            virtual_mahjong_board, events
        )

        while current_player != -2 and defg_count < max_defg_count and event[0] != "init":
            if len(events) > 0 and events[0][0] in ["n", "reach"]:  # recompute features
                temp_sub_player.acquire_thrown_feature(iplayer, virtual_mahjong_board)

                safe_tile_types_all = temp_sub_player.safe_tile_types_all.numpy()
                prob_tenpai_all = temp_sub_player.prob_tenpai_all.numpy()
                probs_waiting_all = temp_sub_player.probs_waiting_all.numpy()
                ypred_score_all = temp_sub_player.ypred_score_all.numpy()
                ypred_mean_score_all = temp_sub_player.ypred_mean_score_all.numpy()
                ypred_my_hand_all = temp_sub_player.ypred_my_hand_all.numpy()
                prob_next_use_call_all = temp_sub_player.prob_next_use_call_all.numpy()
                probs_next_call_type_all = temp_sub_player.probs_next_call_type_all.numpy()
                probs_next_thrown_all = temp_sub_player.probs_next_thrown_all.numpy()
                prob_win_tsumo_all = temp_sub_player.prob_win_tsumo_all.numpy()
                prob_win_ron_all = temp_sub_player.prob_win_ron_all.numpy()
                prob_lose_all = temp_sub_player.prob_lose_all.numpy()

            if event[0] == "reach" and event[2] == 1:  # skip the event
                events = []
            elif current_player == -1:
                events = [event]
            else:
                if current_player == iplayer:
                    assert temp_sub_player.thrown_feature_batch is not None
                    events = temp_sub_player.play(
                        current_player, virtual_mahjong_board, event
                    )  # use existing feature
                    if event[0] == "defg":
                        defg_count += 1
                        if virtual_mahjong_board.players[
                            iplayer
                        ].is_reached:  # No prediction, repredict
                            temp_sub_player.predict_hand(iplayer, virtual_mahjong_board)
                        last_thrown_index = virtual_mahjong_board.players[iplayer].hand.index(
                            events[-1][2]
                        )
                        probs_chied_one = temp_sub_player.probs_chied.numpy()[last_thrown_index]
                        probs_poned_one = temp_sub_player.probs_poned.numpy()[last_thrown_index]
                else:
                    assert event[0] in ["n", "defg", "agari"]
                    remain_tile_type_nums = np.array(
                        virtual_mahjong_board.acquire_remain_info(iplayer)
                    )
                    temp_virtual_player.set_virtual_params(
                        iplayer,
                        prob_tenpai_all,
                        probs_waiting_all,
                        ypred_score_all,
                        prob_next_use_call_all,
                        probs_next_call_type_all,
                        probs_next_thrown_all,
                        probs_chied_one,
                        probs_poned_one,
                        safe_tile_types_all,
                        remain_tile_type_nums,
                    )
                    events = temp_virtual_player.play(current_player, virtual_mahjong_board, event)

            remain_tile_type_nums = np.array(virtual_mahjong_board.acquire_remain_info(iplayer))
            virtual_mahjong_game.set_virtual_params(
                iplayer, remain_tile_type_nums, prob_tenpai_all, ypred_my_hand_all
            )
            current_player, virtual_mahjong_board, event = virtual_mahjong_game.get_next_state(
                virtual_mahjong_board, events
            )

        if current_player == -2:  # owari points to owari rank
            owari_ranks = np.argsort(np.argsort(-virtual_mahjong_board.owari_points))
            value = rank_value[owari_ranks[iplayer]]

        elif event[0] == "init":  # score to owari class
            player_scores = list(virtual_mahjong_board.player_scores)
            player_scores = player_scores[iplayer:] + player_scores[:iplayer]  # iplayer at first
            logits_owari_class = temp_netRank(
                torch.FloatTensor(
                    player_scores
                    + [
                        virtual_mahjong_board.num_round,
                        (virtual_mahjong_board.oya - iplayer) % NUM_PLAYER,
                        virtual_mahjong_board.current_round,
                        virtual_mahjong_board.combo,
                        virtual_mahjong_board.reach_stick,
                    ]
                )
                .to(device)
                .unsqueeze(0)
            )[0]
            probs_owari_class = F.softmax(logits_owari_class, dim=-1).cpu().detach().numpy()
            value = np.sum(probs_owari_class * rank_value)

        else:  # predicted score to owari class
            temp_sub_player.predict_hand(iplayer, virtual_mahjong_board)

            ypred_mean_score = temp_sub_player.ypred_mean_score.numpy()
            prob_win_tsumo = temp_sub_player.prob_win_tsumo.numpy()
            prob_win_ron = temp_sub_player.prob_win_ron.numpy()
            prob_lose = temp_sub_player.prob_lose.numpy()

            basic_score = np.exp(ypred_mean_score) / 4.0
            if ypred_mean_score < np.log(10.0) - 0.1:
                basic_score = 0.0

            if virtual_mahjong_board.check_player_is_tenpai(iplayer):
                waiting_score_np = np.array(virtual_mahjong_board.players[iplayer].waiting_score)
                if np.all(waiting_score_np == 0):
                    basic_score = 0.0
                else:
                    basic_score = np.mean(waiting_score_np[waiting_score_np > 0]) / 4.0
                gariten_flag = True
                for tile_type in virtual_mahjong_board.players[iplayer].waiting_type:
                    if remain_tile_type_nums[tile_type] > 0:
                        gariten_flag = False
                        break
                if gariten_flag:
                    basic_score = 0.0

            if basic_score == 0.0:
                prob_win_tsumo = 0.0
                prob_win_ron = 0.0

            if virtual_mahjong_board.players[iplayer].is_furiten:
                prob_win_ron = 0.0

            probs = np.zeros((NUM_PLAYER, NUM_PLAYER), dtype="float32")

            probs[0][0] = prob_win_tsumo
            probs[0][1] = prob_win_ron * prob_lose_all[1] / np.sum(prob_lose_all[1:])
            probs[0][2] = prob_win_ron * prob_lose_all[2] / np.sum(prob_lose_all[1:])
            probs[0][3] = prob_win_ron * prob_lose_all[3] / np.sum(prob_lose_all[1:])

            probs[1][0] = prob_lose * prob_win_ron_all[1] / np.sum(prob_win_ron_all[1:])
            probs[1][1] = prob_win_tsumo_all[1]
            probs[1][2] = max((prob_win_ron_all[1] - probs[1][0]) / 2.0, 0.0)
            probs[1][3] = max((prob_win_ron_all[1] - probs[1][0]) / 2.0, 0.0)

            probs[2][0] = prob_lose * prob_win_ron_all[2] / np.sum(prob_win_ron_all[1:])
            probs[2][1] = max((prob_win_ron_all[2] - probs[2][0]) / 2.0, 0.0)
            probs[2][2] = prob_win_tsumo_all[2]
            probs[2][3] = max((prob_win_ron_all[2] - probs[2][0]) / 2.0, 0.0)

            probs[3][0] = prob_lose * prob_win_ron_all[3] / np.sum(prob_win_ron_all[1:])
            probs[3][1] = max((prob_win_ron_all[3] - probs[3][0]) / 2.0, 0.0)
            probs[3][2] = max((prob_win_ron_all[3] - probs[3][0]) / 2.0, 0.0)
            probs[3][3] = prob_win_tsumo_all[3]

            if np.sum(probs) > 1.0:
                probs = probs / np.sum(probs)

            basic_scores = np.array(
                [basic_score]
                + [np.exp(ypred_mean_score_all[j]) / 4.0 for j in range(1, NUM_PLAYER)]
            )

            value = 0.0
            for j in range(NUM_PLAYER):
                for k in range(NUM_PLAYER):
                    jplayer = (iplayer + j) % NUM_PLAYER
                    kplayer = (iplayer + k) % NUM_PLAYER

                    round_scores = virtual_mahjong_board.compute_score(
                        jplayer, kplayer, basic_scores[j], use_sticks=True
                    )
                    virtual_mahjong_board.player_scores = (
                        virtual_mahjong_board.player_scores + round_scores
                    )

                    oya, current_round, combo = (
                        virtual_mahjong_board.oya,
                        virtual_mahjong_board.current_round,
                        virtual_mahjong_board.combo,
                    )
                    last_chin = oya
                    if jplayer == virtual_mahjong_board.oya:
                        combo += 1
                    else:
                        combo = 0
                        oya = (oya + 1) % NUM_PLAYER
                        current_round += 1

                    if (
                        (current_round >= virtual_mahjong_board.max_num_round)
                        or (
                            current_round >= virtual_mahjong_board.num_round
                            and np.max(virtual_mahjong_board.player_scores)
                            >= virtual_mahjong_board.target_score
                            and (
                                combo == 0
                                or np.argmax(virtual_mahjong_board.player_scores) == last_chin
                            )
                        )
                        or (
                            current_round == virtual_mahjong_board.num_round - 1
                            and np.max(virtual_mahjong_board.player_scores)
                            >= virtual_mahjong_board.target_score
                            and (
                                combo >= 1
                                and np.argmax(virtual_mahjong_board.player_scores) == last_chin
                            )
                        )
                        or (np.min(virtual_mahjong_board.player_scores) < 0.0)
                    ):
                        virtual_mahjong_board.process_owari()
                        owari_ranks = np.argsort(np.argsort(-virtual_mahjong_board.owari_points))
                        value += probs[j][k] * rank_value[owari_ranks[iplayer]]
                    else:
                        player_scores = list(virtual_mahjong_board.player_scores)
                        player_scores = (
                            player_scores[iplayer:] + player_scores[:iplayer]
                        )  # iplayer at first
                        logits_owari_class = temp_netRank(
                            torch.FloatTensor(
                                player_scores
                                + [
                                    virtual_mahjong_board.num_round,
                                    (oya - iplayer) % NUM_PLAYER,
                                    current_round,
                                    combo,
                                    0,
                                ]
                            )
                            .to(device)
                            .unsqueeze(0)
                        )[0]
                        probs_owari_class = (
                            F.softmax(logits_owari_class, dim=-1).cpu().detach().numpy()
                        )
                        value += probs[j][k] * np.sum(probs_owari_class * rank_value)

                    virtual_mahjong_board.player_scores = (
                        virtual_mahjong_board.player_scores - round_scores
                    )

            tenpai_players = virtual_mahjong_game.compute_virtual_tenpai_players(
                virtual_mahjong_board
            )
            chin_is_tenpai = virtual_mahjong_board.oya in tenpai_players
            round_scores = virtual_mahjong_board.compute_ryuukyoku_scores(tenpai_players)
            virtual_mahjong_board.player_scores = virtual_mahjong_board.player_scores + round_scores

            oya, current_round, combo = (
                virtual_mahjong_board.oya,
                virtual_mahjong_board.current_round,
                virtual_mahjong_board.combo,
            )
            last_chin = oya
            combo += 1
            if not chin_is_tenpai:
                oya = (oya + 1) % NUM_PLAYER
                current_round += 1

            if (
                (current_round >= virtual_mahjong_board.max_num_round)
                or (
                    current_round >= virtual_mahjong_board.num_round
                    and (
                        (
                            np.max(virtual_mahjong_board.player_scores)
                            >= virtual_mahjong_board.target_score
                            and not chin_is_tenpai
                        )
                        or (
                            np.max(virtual_mahjong_board.player_scores)
                            >= virtual_mahjong_board.target_score
                            and chin_is_tenpai
                            and np.argmax(virtual_mahjong_board.player_scores) == last_chin
                        )
                    )
                )
                or (
                    current_round == virtual_mahjong_board.num_round - 1
                    and (
                        np.max(virtual_mahjong_board.player_scores)
                        >= virtual_mahjong_board.target_score
                        and chin_is_tenpai
                        and np.argmax(virtual_mahjong_board.player_scores) == last_chin
                    )
                )
                or (np.min(virtual_mahjong_board.player_scores) < 0)
            ):
                virtual_mahjong_board.process_owari()
                owari_ranks = np.argsort(np.argsort(-virtual_mahjong_board.owari_points))
                value += (1.0 - np.sum(probs)) * rank_value[owari_ranks[iplayer]]
            else:
                player_scores = list(virtual_mahjong_board.player_scores)
                player_scores = (
                    player_scores[iplayer:] + player_scores[:iplayer]
                )  # iplayer at first
                logits_owari_class = temp_netRank(
                    torch.FloatTensor(
                        player_scores
                        + [
                            virtual_mahjong_board.num_round,
                            (oya - iplayer) % NUM_PLAYER,
                            current_round,
                            combo,
                            virtual_mahjong_board.reach_stick,
                        ]
                    )
                    .to(device)
                    .unsqueeze(0)
                )[0]
                probs_owari_class = F.softmax(logits_owari_class, dim=-1).cpu().detach().numpy()
                value += (1.0 - np.sum(probs)) * np.sum(probs_owari_class * rank_value)

            virtual_mahjong_board.player_scores = virtual_mahjong_board.player_scores - round_scores

        del virtual_mahjong_game
        del virtual_mahjong_board
        del temp_virtual_player

        return value

    def play_reach(self, iplayer, mahjong_board):
        prob = self._prob_reach
        thrown_tile = self._thrown_tile

        virtual_events = [
            [("reach", iplayer, 1), ("defg", iplayer, thrown_tile, None)],
            [("defg", iplayer, thrown_tile, None)],
        ]
        virtual_probs = [prob, 1.0 - prob]
        probs = self.get_action_prob(iplayer, mahjong_board, virtual_events, virtual_probs)
        if self.is_greedy:
            prob = float(probs[0] >= 0.5)
        else:
            prob = probs[0]
        do_reach = int(np.random.random_sample() < prob)

        if do_reach == 1:
            return [("reach", iplayer, 1)]
        else:
            return []

    def play_defg(self, iplayer, mahjong_board, event):
        hand = mahjong_board.players[iplayer].hand
        if mahjong_board.players[iplayer].is_reached:  # should tsumo-giri
            thrown_tile = hand[-1]
            return [("defg", iplayer, thrown_tile, None)]

        self.reset_local_variables()
        self.sub_player.acquire_thrown_feature(iplayer, mahjong_board)
        probs, prob_reach = self.sub_player.predict_hand(iplayer, mahjong_board, "defg")

        virtual_events = [[("defg", iplayer, thrown_tile, None)] for thrown_tile in hand]
        virtual_probs = probs
        probs_init = self.get_action_prob(iplayer, mahjong_board, virtual_events, virtual_probs)
        if self.is_greedy:
            probs = np.zeros((14,), dtype="float")
            probs[np.argmax(probs_init)] = 1.0
        else:
            probs = probs_init
        throw_index = np.random.choice(len(probs), p=probs)
        thrown_tile = hand[throw_index]
        self._prob_reach = prob_reach[throw_index]
        self._thrown_tile = thrown_tile
        return [("defg", iplayer, thrown_tile, None)]

    def play_tsumo(self, iplayer, mahjong_board, event):
        self.reset_local_variables()
        self.sub_player.acquire_thrown_feature(iplayer, mahjong_board)
        prob = self.sub_player.predict_hand(iplayer, mahjong_board, "tsumo")

        defg_events = self.sub_player.play_defg(
            iplayer, mahjong_board, ("defg", iplayer)
        )  # We use sub-player at this time.
        virtual_events = [[event], defg_events]
        virtual_probs = [prob, 1.0 - prob]
        probs = self.get_action_prob(iplayer, mahjong_board, virtual_events, virtual_probs)
        if self.is_greedy:
            prob = float(probs[0] >= 0.5)
        else:
            prob = probs[0]
        do_tsumo = int(np.random.random_sample() < prob)

        if do_tsumo == 1:
            return [event]
        else:
            return []

    def play_ron(self, iplayer, mahjong_board, event):
        hand = mahjong_board.players[iplayer].hand
        hand_array = np.array(hand)
        agari_tile = mahjong_board.agari_tile

        self.reset_local_variables()
        self.sub_player.acquire_thrown_feature(iplayer, mahjong_board)
        probs_init = self.sub_player.predict_hand(iplayer, mahjong_board, "ron")  # 14 * 5
        prob = 1.0
        if np.sum(hand_array // 4 == agari_tile // 4) > 0:
            prob = min(prob, np.min(probs_init[hand_array // 4 == agari_tile // 4, 2]))
        if agari_tile // 4 < 27:
            if (agari_tile // 4) % 9 >= 1 and np.sum(hand_array // 4 == agari_tile // 4 - 1) > 0:
                prob = min(prob, np.min(probs_init[hand_array // 4 == agari_tile // 4 - 1, 3]))
            if (agari_tile // 4) % 9 >= 2 and np.sum(hand_array // 4 == agari_tile // 4 - 2) > 0:
                prob = min(prob, np.min(probs_init[hand_array // 4 == agari_tile // 4 - 2, 4]))
            if (agari_tile // 4) % 9 <= 7 and np.sum(hand_array // 4 == agari_tile // 4 + 1) > 0:
                prob = min(prob, np.min(probs_init[hand_array // 4 == agari_tile // 4 + 1, 1]))
            if (agari_tile // 4) % 9 <= 6 and np.sum(hand_array // 4 == agari_tile // 4 + 2) > 0:
                prob = min(prob, np.min(probs_init[hand_array // 4 == agari_tile // 4 + 2, 0]))

        agari_from_who = event[2][0]
        decline = (
            ("tuvw", (agari_from_who + 1) % NUM_PLAYER)
            if mahjong_board.remain_tile_num
            else ("ryuukyoku", "")
        )
        virtual_events = [[event], [decline]]
        virtual_probs = [prob, 1.0 - prob]
        probs = self.get_action_prob(iplayer, mahjong_board, virtual_events, virtual_probs)
        if self.is_greedy:
            prob = float(probs[0] >= 0.5)
        else:
            prob = probs[0]
        do_ron = int(np.random.random_sample() < prob)

        if do_ron == 1:
            return [event]
        else:
            return []

    def play_chi(self, iplayer, mahjong_board, event):
        def compute_chi_prob(chi_type, probs):
            prob = 1.0 - (1.0 - probs[chi_type - 1]) * (1.0 - probs[chi_type])
            return prob

        def compete_two_chi_types(chi_type_1, chi_type_2, probs):
            prob_1 = probs[chi_type_1 - 1] * probs[chi_type_1]
            prob_2 = probs[chi_type_2 - 1] * probs[chi_type_2]
            if prob_1 >= prob_2:
                return chi_type_1
            else:
                return chi_type_2

        hand = mahjong_board.players[iplayer].hand
        hand_array = np.array(hand)
        chi_availables = event[3]
        call_tile = chi_availables[0][2][chi_availables[0][1]]

        self.reset_local_variables()
        self.sub_player.acquire_thrown_feature(iplayer, mahjong_board)
        probs_init = self.sub_player.predict_hand(iplayer, mahjong_board, "chi")  # 14 * 4
        type_availables = [False] * 3
        probs = np.array([0.0] * 4)
        for meld_from_who, meld_called, meld_tiles in chi_availables:
            type_availables[meld_called] = True
        chi_univs = (
            hand_array // 4 == call_tile // 4 + 2,
            hand_array // 4 == call_tile // 4 + 1,
            hand_array // 4 == call_tile // 4 - 1,
            hand_array // 4 == call_tile // 4 - 2,
        )
        if type_availables[0]:
            assert np.sum(chi_univs[0]) > 0
            probs[0] = np.max(probs_init[chi_univs[0], 0])
        if type_availables[0] or type_availables[1]:
            assert np.sum(chi_univs[1]) > 0
            probs[1] = np.max(probs_init[chi_univs[1], 1])
        if type_availables[1] or type_availables[2]:
            assert np.sum(chi_univs[2]) > 0
            probs[2] = np.max(probs_init[chi_univs[2], 2])
        if type_availables[2]:
            assert np.sum(chi_univs[3]) > 0
            probs[3] = np.max(probs_init[chi_univs[3], 3])
        type_available_num = np.sum(type_availables)
        if type_available_num == 1:
            chi_type = 1 + np.argmax(type_availables)
        elif type_available_num == 2:
            assert type_availables[1]
            chi_type_1 = 2
            if type_availables[0]:
                chi_type_2 = 1
            else:
                assert type_availables[2]
                chi_type_2 = 3
            chi_type = compete_two_chi_types(chi_type_1, chi_type_2, probs)
        else:
            assert type_available_num == 3
            if probs[0] < 0.5 and probs[0] <= probs[3]:
                chi_type = compete_two_chi_types(2, 3, probs)
            elif probs[3] < 0.5 and probs[3] <= probs[0]:
                chi_type = compete_two_chi_types(2, 1, probs)
            else:
                assert probs[0] >= 0.5 and probs[3] >= 0.5
                chi_type = compete_two_chi_types(1, 3, probs)

        chi_index = -1
        tile1 = hand_array[chi_univs[chi_type - 1]][
            np.argmax(probs_init[chi_univs[chi_type - 1], chi_type - 1])
        ]
        tile2 = hand_array[chi_univs[chi_type]][
            np.argmax(probs_init[chi_univs[chi_type], chi_type])
        ]
        for ichi, (meld_from_who, meld_called, meld_tiles) in enumerate(chi_availables):
            if set(meld_tiles) == {tile1, tile2, call_tile}:
                chi_index = ichi
                break
        assert chi_index >= 0
        prob = compute_chi_prob(chi_type, probs)

        meld_from_who = chi_availables[0][0]
        return_event = ("n", "chi", iplayer, chi_availables[chi_index])
        virtual_events = [[return_event], [("tuvw", (meld_from_who + 1) % NUM_PLAYER)]]
        virtual_probs = [prob, 1.0 - prob]
        probs = self.get_action_prob(iplayer, mahjong_board, virtual_events, virtual_probs)
        if self.is_greedy:
            prob = float(probs[0] >= 0.5)
        else:
            prob = probs[0]
        do_chi = int(np.random.random_sample() < prob)

        if do_chi == 0:
            return []
        else:
            return [return_event]

    def play_pon(self, iplayer, mahjong_board, event):
        hand = mahjong_board.players[iplayer].hand
        hand_array = np.array(hand)
        pon_availables = event[3]
        call_tile = pon_availables[0][2][pon_availables[0][1]]

        self.reset_local_variables()
        self.sub_player.acquire_thrown_feature(iplayer, mahjong_board)
        prob_init = self.sub_player.predict_hand(iplayer, mahjong_board, "pon")  # 14
        pon_univ = hand_array // 4 == call_tile // 4
        assert np.sum(pon_univ) >= 2
        prob = np.max(prob_init[pon_univ])

        pon_index = -1
        argsort_tiles = hand_array[pon_univ][np.argsort(prob_init[pon_univ])]
        tile1 = argsort_tiles[-1]
        tile2 = argsort_tiles[-2]
        for ipon, (meld_from_who, meld_called, meld_tiles) in enumerate(pon_availables):
            if set(meld_tiles) == {tile1, tile2, call_tile}:
                pon_index = ipon
                break
        assert pon_index >= 0

        meld_from_who = pon_availables[0][0]
        return_event = ("n", "pon", iplayer, pon_availables[pon_index])
        virtual_events = [[return_event], [("tuvw", (meld_from_who + 1) % NUM_PLAYER)]]
        virtual_probs = [prob, 1.0 - prob]
        probs = self.get_action_prob(iplayer, mahjong_board, virtual_events, virtual_probs)
        if self.is_greedy:
            prob = float(probs[0] >= 0.5)
        else:
            prob = probs[0]
        do_pon = int(np.random.random_sample() < prob)

        if do_pon == 0:
            return []
        else:
            return [return_event]

    def play_daiminkan(self, iplayer, mahjong_board, event):
        self.reset_local_variables()
        return self.sub_player.play_daiminkan(iplayer, mahjong_board, event)

    def play_chakan(self, iplayer, mahjong_board, event):
        self.reset_local_variables()
        self.sub_player.acquire_thrown_feature(iplayer, mahjong_board)
        return self.sub_player.play_chakan(
            iplayer, mahjong_board, event
        )  # No tree search for chakan

    def play_ankan(self, iplayer, mahjong_board, event):
        self.reset_local_variables()
        self.sub_player.acquire_thrown_feature(iplayer, mahjong_board)
        return self.sub_player.play_ankan(iplayer, mahjong_board, event)  # No tree search for ankan

    def play_yao9(self, iplayer, mahjong_board, event):
        self.reset_local_variables()
        self.sub_player.acquire_thrown_feature(iplayer, mahjong_board)
        return self.sub_player.play_yao9(iplayer, mahjong_board, event)  # No tree search for yao9
