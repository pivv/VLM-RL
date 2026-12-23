"""Seat features and legacy log annotations. Adapted from japanese-mahjong-ai (268cf7a)."""

from collections import defaultdict

import numpy as np

from .constants import (
    NUM_TILE_TYPE,
)


class Features:
    def acquire_tile_info(
        self,
        tile,
        doras,
        akadoras,
        round_wind,
        player_wind,
        is_safe,
        num_remain,
        tile_num=None,
    ):
        if tile >= 0:
            tile_type = tile // 4
        else:  # None tile
            tile_type = NUM_TILE_TYPE
        num_dora_in_tile = 0
        is_previous_dora = False
        is_next_dora = False
        is_previous_previous_dora = False
        is_next_next_dora = False
        for dora in doras:
            if dora == tile_type:
                num_dora_in_tile += 1
            if dora < 27 and dora % 9 > 0 and tile_type == dora - 1:
                is_previous_dora = True
            if dora < 27 and dora % 9 > 1 and tile_type == dora - 2:
                is_previous_previous_dora = True
            if dora < 27 and dora % 9 < 8 and tile_type == dora + 1:
                is_next_dora = True
            if dora < 27 and dora % 9 < 7 and tile_type == dora + 2:
                is_next_next_dora = True
        is_akadora = tile in akadoras
        is_round_wind = tile_type == round_wind
        is_player_wind = tile_type == player_wind

        # tile_type, num_dora_in_tile, is_round_wind, is_player_wind, is_safe, num_remain
        # Now make to list
        if tile_num is None:
            tile_info = [0] * (
                1 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 3 + 1
            )  # 13, case of thrown
        else:
            tile_info = [0] * (
                1 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 3 + 1 + 4
            )  # 17, case of hand
        assert tile_type < NUM_TILE_TYPE + 1
        tile_info[0] = tile_type
        tile_info[1] = num_dora_in_tile
        tile_info[2] = int(is_previous_dora)
        tile_info[3] = int(is_next_dora)
        tile_info[4] = int(is_previous_previous_dora)
        tile_info[5] = int(is_next_next_dora)
        tile_info[6] = int(is_akadora)
        tile_info[7] = int(is_round_wind)
        tile_info[8] = int(is_player_wind)
        for j in range(3):
            tile_info[9 + j] = int(is_safe[j])
        tile_info[12] = num_remain
        if tile_num is not None:
            assert tile_num < 4
            tile_info[13 + tile_num] = 1
        return tile_info

    def acquire_player_tile_info(
        self, iplayer, tile, tile_num=None
    ):  # all info can be collected from opponent
        if tile >= 0:
            tile_type = tile // 4
        else:  # None tile
            tile_type = NUM_TILE_TYPE
        round_wind = self.compute_round_wind_tile_type()
        player_wind = self.compute_player_wind_tile_type(iplayer)
        is_safe = [False] * (self.num_player - 1)
        for j in range(self.num_player - 1):
            jplayer = (iplayer + 1 + j) % self.num_player
            is_safe[j] = tile_type in (
                self.players[jplayer].safe_tile_types
                + [t // 4 for t in self.players[jplayer].thrown]
            )  # safe tile throwing
        if tile_type < NUM_TILE_TYPE:
            num_remain = self.remain_tile_type_nums[tile_type]
        else:
            num_remain = 0
        return self.acquire_tile_info(
            tile,
            self.doras,
            self.akadoras,
            round_wind,
            player_wind,
            is_safe,
            num_remain,
            tile_num,
        )

    def acquire_meld_info(
        self, meld_tiles, meld_type, doras, akadoras, round_wind, player_wind, meld_num
    ):
        # meld_type is either 'schunz', 'minkou', 'ankan', 'minkan'.
        meld_tiles = np.array(meld_tiles)
        tile_type = meld_tiles[0] // 4
        if meld_type == "schunz":
            meld_index = (tile_type // 9) * 7 + (tile_type % 9)
            assert meld_index < 21
        elif meld_type == "minkou":
            meld_index = 21 + tile_type
        elif meld_type == "minkan":
            meld_index = 55 + tile_type
        else:
            assert meld_type == "ankan"
            meld_index = 89 + tile_type
        num_dora_in_meld = 0
        for dora in doras:
            num_dora_in_meld += np.sum(meld_tiles // 4 == dora)
        num_akadora_in_meld = 0
        for akadora in akadoras:
            num_akadora_in_meld += np.sum(meld_tiles == akadora)
        is_round_wind = tile_type == round_wind
        is_player_wind = tile_type == player_wind

        meld_info = [0] * (1 + 1 + 1 + 1 + 1 + 4)  # 9
        meld_info[0] = meld_index
        meld_info[1] = num_dora_in_meld
        meld_info[2] = num_akadora_in_meld
        meld_info[3] = int(is_round_wind)
        meld_info[4] = int(is_player_wind)
        assert meld_num < 4
        meld_info[5 + meld_num] = 1
        return meld_info

    def acquire_player_meld_info(self, iplayer, meld_tiles, meld_type, meld_num):
        round_wind = self.compute_round_wind_tile_type()
        player_wind = self.compute_player_wind_tile_type(iplayer)
        return self.acquire_meld_info(
            meld_tiles,
            meld_type,
            self.doras,
            self.akadoras,
            round_wind,
            player_wind,
            meld_num,
        )

    def acquire_remain_info(self, iplayer):  # these cannot be collected from opponent
        remain_tile_type_nums = self.remain_tile_type_nums[:]  # 34
        for tile in self.players[iplayer].hand:
            remain_tile_type_nums[tile // 4] -= 1
            assert remain_tile_type_nums[tile // 4] >= 0
        return remain_tile_type_nums

    def acquire_player_furiten_info(
        self, iplayer, use_temp_furiten=True
    ):  # all info can be collected from opponent
        safe_tile_types = [0] * 34  # 34
        for tile in self.players[iplayer].thrown:
            safe_tile_types[tile // 4] = 1
        if use_temp_furiten:
            for tile_type in self.players[iplayer].safe_tile_types:
                safe_tile_types[tile_type] = 1
        return safe_tile_types

    def acquire_round_info(self, iplayer):  # fixed in round
        round = self.current_round
        combo = self.combo
        reach_stick = self.reach_stick
        round_wind = self.compute_round_wind_tile_type()
        player_wind = self.compute_player_wind_tile_type(iplayer)
        score_diffs = []
        for j in range(self.num_player - 1):
            jplayer = (iplayer + 1 + j) % self.num_player
            score_diff = self.player_scores[jplayer] - self.player_scores[iplayer]
            score_diffs.append(score_diff)
        remain_tile_num = self.remain_tile_num
        num_throw = len(self.players[iplayer].thrown)
        is_menzen = self.check_player_is_menzen(iplayer)
        is_reached = self.players[iplayer].is_reached
        is_double_reached = self.players[iplayer].is_double_reached
        is_ready_to_reach = self.players[iplayer].is_ready_to_reach

        round_info = [0] * (
            1 + 1 + 1 + 1 + 1 + 4 + 4 + 3 + 1 + 34 + 1 + 1 + 1 + 1
        )  # 55
        round_info[0] = self.num_round
        round_info[1] = self.max_num_round
        round_info[2] = round
        round_info[3] = combo
        round_info[4] = reach_stick
        assert (0 <= (round_wind - 27) < 4) and (0 <= (player_wind - 27) < 4)
        round_info[5 + (round_wind - 27)] = 1
        round_info[9 + (player_wind - 27)] = 1
        round_info[13:16] = score_diffs
        round_info[16] = remain_tile_num
        for tile_type in self.doras:
            assert tile_type < NUM_TILE_TYPE
            round_info[17 + tile_type] += 1
        round_info[51] = num_throw
        round_info[52] = int(is_menzen)
        round_info[53] = int(is_reached) + int(is_double_reached)
        round_info[54] = int(is_ready_to_reach)
        return round_info

    def acquire_player_melds_info(self, iplayer):
        melds_info = []  # 9 * num_mentsu
        tile_nums = defaultdict(int)
        for schunz in self.players[iplayer].chis:
            melds_info.append(
                self.acquire_player_meld_info(
                    iplayer, schunz, "schunz", tile_nums[schunz[0] // 4]
                )
            )
            tile_nums[schunz[0] // 4] += 1
        for minkou in self.players[iplayer].pons:
            melds_info.append(
                self.acquire_player_meld_info(iplayer, minkou, "minkou", 0)
            )
        for minkan in self.players[iplayer].daiminkans + self.players[iplayer].chakans:
            melds_info.append(
                self.acquire_player_meld_info(iplayer, minkan, "minkan", 0)
            )
        for ankan in self.players[iplayer].ankans:
            melds_info.append(self.acquire_player_meld_info(iplayer, ankan, "ankan", 0))
        assert len(melds_info) <= 4
        return melds_info

    def acquire_player_cum_melds_info(self, iplayer):
        melds_info = []  # 9 * (2 * num_mentsu)
        tile_nums = defaultdict(int)
        for (imeld, meld), meld_from_who, cum_meld_type in zip(
            enumerate(self.players[iplayer].cumulative_melds),
            self.players[iplayer].cumulative_melds_from_who,
            self.players[iplayer].cumulative_melds_type,
        ):
            if cum_meld_type == "chi":
                melds_info.append(
                    self.acquire_player_meld_info(
                        iplayer, meld, "schunz", tile_nums[meld[0] // 4]
                    )
                )
                tile_nums[meld[0] // 4] += 1
            elif cum_meld_type == "pon":
                melds_info.append(
                    self.acquire_player_meld_info(iplayer, meld, "minkou", 0)
                )
            elif cum_meld_type == "chakan" or cum_meld_type == "daiminkan":
                melds_info.append(
                    self.acquire_player_meld_info(iplayer, meld, "minkan", 0)
                )
            else:
                assert cum_meld_type == "ankan"
                melds_info.append(
                    self.acquire_player_meld_info(iplayer, meld, "ankan", 0)
                )
        assert len(melds_info) <= 8
        return melds_info

    def acquire_player_mask_melds_info(self, iplayer):
        mask_melds_info = [0] * len(
            self.players[iplayer].cumulative_melds
        )  # (2 * num_mentsu)
        pon_dict = {}
        for (imeld, meld), meld_from_who, cum_meld_type in zip(
            enumerate(self.players[iplayer].cumulative_melds),
            self.players[iplayer].cumulative_melds_from_who,
            self.players[iplayer].cumulative_melds_type,
        ):
            if cum_meld_type == "pon":
                pon_dict[meld[0] // 4] = imeld
            elif cum_meld_type == "chakan":
                mask_melds_info[pon_dict[meld[0] // 4]] = 1
        assert len(mask_melds_info) <= 8
        return mask_melds_info

    def acquire_player_basic_hand_info(self, iplayer):
        basic_hand_info = []  # 22 * len(hand)
        tile_nums = defaultdict(int)
        thrown_type = np.array([t // 4 for t in self.players[iplayer].thrown])
        for tile in self.players[iplayer].hand:
            tile_info = self.acquire_player_tile_info(
                iplayer, tile, tile_nums[tile // 4]
            )
            tile_nums[tile // 4] += 1
            is_furiten = np.sum(thrown_type == tile // 4) > 0
            is_previous_furiten = (
                np.sum(
                    np.logical_and.reduce(
                        [
                            thrown_type < 27,
                            thrown_type % 9 > 0,
                            thrown_type - 1 == tile // 4,
                        ]
                    )
                )
                > 0
            )
            is_previous_previous_furiten = (
                np.sum(
                    np.logical_and.reduce(
                        [
                            thrown_type < 27,
                            thrown_type % 9 > 1,
                            thrown_type - 2 == tile // 4,
                        ]
                    )
                )
                > 0
            )
            is_next_furiten = (
                np.sum(
                    np.logical_and.reduce(
                        [
                            thrown_type < 27,
                            thrown_type % 9 < 8,
                            thrown_type + 1 == tile // 4,
                        ]
                    )
                )
                > 0
            )
            is_next_next_furiten = (
                np.sum(
                    np.logical_and.reduce(
                        [
                            thrown_type < 27,
                            thrown_type % 9 < 7,
                            thrown_type + 2 == tile // 4,
                        ]
                    )
                )
                > 0
            )
            tile_info = (
                tile_info[:-4]
                + [
                    int(is_furiten),
                    int(is_previous_furiten),
                    int(is_next_furiten),
                    int(is_previous_previous_furiten),
                    int(is_next_next_furiten),
                ]
                + tile_info[-4:]
            )
            basic_hand_info.append(tile_info)
        assert len(basic_hand_info) <= 14
        return basic_hand_info

    def acquire_player_mask_hand_info(self, iplayer):
        mask_hand_info = [0] * len(self.players[iplayer].hand)
        for tile in self.players[iplayer].tiles_cannot_be_thrown:
            if tile in self.players[iplayer].hand:
                tile_index = self.players[iplayer].hand.index(tile)
                mask_hand_info[tile_index] = 1
        return mask_hand_info

    def add_hand_info_to_player(
        self, iplayer, selected_tile=-1, hand_infos_to_add=None
    ):

        HAND_TILE_INFO_DIMENSION = 22
        MELD_INFO_DIMENSION = 9
        ROUND_INFO_DIMENSION = 55
        HAND_INPUT_DIMENSION = 593
        HAND_DATA_DIMENSION = 879

        thrown_tile_index_infos = []
        for j in range(self.num_player):
            jplayer = (iplayer + j) % self.num_player
            thrown_tile_index_infos.append(len(self.players[jplayer].thrown))
        basic_hand_info = self.acquire_player_basic_hand_info(iplayer)
        mask_hand_info = self.acquire_player_mask_hand_info(iplayer)
        melds_info = self.acquire_player_melds_info(iplayer)
        round_info = self.acquire_round_info(iplayer)  # 53
        remain_tile_type_nums = self.acquire_remain_info(iplayer)
        safe_tile_type_infos = []  # 34 * 4
        safe_tile_type_infos.append(
            self.acquire_player_furiten_info(iplayer, use_temp_furiten=False)
        )
        for j in range(self.num_player - 1):
            jplayer = (iplayer + 1 + j) % self.num_player
            safe_tile_type_infos.append(
                self.acquire_player_furiten_info(jplayer, use_temp_furiten=True)
            )

        ippatsu_infos = [
            int(self.players[(iplayer + j) % self.num_player].is_ippatsu)
            for j in range(self.num_player)
        ]

        if selected_tile >= 0:
            tile_index = self.players[iplayer].hand.index(selected_tile)
        else:
            tile_index = -1

        tsumo_info = -1
        ron_infos = [[-1, -1, -1, -1, -1] for _ in range(14)]
        chi_infos = [[-1, -1, -1, -1] for _ in range(14)]
        pon_infos = [-1] * 14
        chakan_infos = [-1] * 14
        daiminkan_infos = [-1] * 14
        ankan_infos = [-1] * 14
        yao9_info = -1

        mean_score = -1

        reach_infos = [-1] * 14  # added later
        chi_by_other_infos = [[-1, -1, -1] for _ in range(14)]  # added_later
        pon_by_other_infos = [[-1, -1, -1] for _ in range(14)]  # added_later
        if selected_tile >= 0:
            hand_type = np.array([t // 4 for t in self.players[iplayer].hand])
            for index in np.where(hand_type == selected_tile // 4)[0]:
                chi_by_other_infos[index] = [0, 0, 0]
                pon_by_other_infos[index] = [0, 0, 0]

        if hand_infos_to_add is not None:
            if "tsumo" in hand_infos_to_add:
                tsumo_info = 0
            if "ron" in hand_infos_to_add:
                agari_tile = hand_infos_to_add["ron"]
                agari_tile_type = agari_tile // 4
                hand_type = np.array([t // 4 for t in self.players[iplayer].hand])
                for index in np.where(hand_type == agari_tile_type)[0]:
                    ron_infos[index][2] = 0
                if agari_tile_type < 27 and agari_tile_type % 9 > 0:
                    for index in np.where(hand_type == agari_tile_type - 1)[0]:
                        ron_infos[index][3] = 0
                if agari_tile_type < 27 and agari_tile_type % 9 > 1:
                    for index in np.where(hand_type == agari_tile_type - 2)[0]:
                        ron_infos[index][4] = 0
                if agari_tile_type < 27 and agari_tile_type % 9 < 8:
                    for index in np.where(hand_type == agari_tile_type + 1)[0]:
                        ron_infos[index][1] = 0
                if agari_tile_type < 27 and agari_tile_type % 9 < 7:
                    for index in np.where(hand_type == agari_tile_type + 2)[0]:
                        ron_infos[index][0] = 0
            if "chi" in hand_infos_to_add:
                chi_availables = hand_infos_to_add["chi"]
                for meld_from_who, meld_called, meld_tiles in chi_availables:
                    if meld_called == 0:  # [tile, tile1, tile2]
                        tile1 = meld_tiles[1]
                        tile2 = meld_tiles[2]
                        chi_infos[self.players[iplayer].hand.index(tile1)][1] = 0
                        chi_infos[self.players[iplayer].hand.index(tile2)][0] = 0
                    elif meld_called == 1:  # [tile1, tile, tile2]
                        tile1 = meld_tiles[0]
                        tile2 = meld_tiles[2]
                        chi_infos[self.players[iplayer].hand.index(tile1)][2] = 0
                        chi_infos[self.players[iplayer].hand.index(tile2)][1] = 0
                    else:
                        assert meld_called == 2  # [tile1, tile2, tile]
                        tile1 = meld_tiles[0]
                        tile2 = meld_tiles[1]
                        chi_infos[self.players[iplayer].hand.index(tile1)][3] = 0
                        chi_infos[self.players[iplayer].hand.index(tile2)][2] = 0
            if "pon" in hand_infos_to_add:
                pon_availables = hand_infos_to_add["pon"]
                for meld_from_who, meld_called, meld_tiles in pon_availables:
                    for i in range(3):
                        if i != meld_called:
                            pon_infos[
                                self.players[iplayer].hand.index(meld_tiles[i])
                            ] = 0
            if "chakan" in hand_infos_to_add:
                chakan_availables = hand_infos_to_add["chakan"]
                for meld_from_who, meld_called, meld_tiles in chakan_availables:
                    chakan_infos[self.players[iplayer].hand.index(meld_tiles[-1])] = 0
            if "daiminkan" in hand_infos_to_add:
                daiminkan_availables = hand_infos_to_add["daiminkan"]
                assert len(daiminkan_availables) == 1
                meld_from_who, meld_called, meld_tiles = daiminkan_availables[0]
                for i in range(4):
                    if i != meld_called:
                        daiminkan_infos[
                            self.players[iplayer].hand.index(meld_tiles[i])
                        ] = 0
            if "ankan" in hand_infos_to_add:
                ankan_availables = hand_infos_to_add["ankan"]
                for meld_from_who, meld_called, meld_tiles in ankan_availables:
                    for i in range(4):
                        ankan_infos[self.players[iplayer].hand.index(meld_tiles[i])] = 0
            if "yao9" in hand_infos_to_add:
                yao9_info = 0
            if "score" in hand_infos_to_add:  # No late info!
                mean_score = hand_infos_to_add["score"]

        next_tile = -1  # added later

        connection_info = int(self.players[iplayer].is_connected)

        hand_info = []
        hand_info += thrown_tile_index_infos
        hand_info.append(len(basic_hand_info))
        for it in range(len(basic_hand_info)):
            hand_info += basic_hand_info[it]
        hand_info += [-1] * ((14 - len(basic_hand_info)) * HAND_TILE_INFO_DIMENSION)
        hand_info.append(len(melds_info))
        for it in range(len(melds_info)):
            hand_info += melds_info[it]
        hand_info += [-1] * ((4 - len(melds_info)) * MELD_INFO_DIMENSION)
        hand_info += round_info
        hand_info += remain_tile_type_nums
        for j in range(self.num_player):
            hand_info += safe_tile_type_infos[j]
        hand_info += mask_hand_info
        hand_info += [0] * (14 - len(mask_hand_info))
        hand_info += ippatsu_infos

        hand_info.append(tile_index)
        hand_info.append(tsumo_info)
        for it in range(14):
            hand_info += ron_infos[it]
        for it in range(14):
            hand_info += chi_infos[it]
        hand_info += pon_infos
        hand_info += chakan_infos
        hand_info += daiminkan_infos
        hand_info += ankan_infos
        hand_info.append(yao9_info)

        hand_info.append(mean_score)
        hand_info += reach_infos
        for it in range(14):
            hand_info += chi_by_other_infos[it]
        for it in range(14):
            hand_info += pon_by_other_infos[it]

        hand_info.append(next_tile)

        hand_info.append(connection_info)

        assert len(hand_info) == (
            4
            + 1
            + 14 * HAND_TILE_INFO_DIMENSION
            + 1
            + 4 * MELD_INFO_DIMENSION
            + ROUND_INFO_DIMENSION
            + NUM_TILE_TYPE
            + 4 * NUM_TILE_TYPE
            + 14
            + 4
            + 1
            + 1
            + 14 * 5
            + 14 * 4
            + 14
            + 14
            + 14
            + 14
            + 1
            + 1
            + 14
            + 14 * 3
            + 14 * 3
            + 1
            + 1
        )
        assert len(hand_info) == HAND_DATA_DIMENSION
        if np.all(
            np.array(hand_info[HAND_INPUT_DIMENSION : HAND_DATA_DIMENSION - 1]) == -1
        ):  # kokushi, not append data
            assert "ron" in hand_infos_to_add and hand_infos_to_add["ron"] // 4 in [
                0,
                8,
                9,
                17,
                18,
                26,
                27,
                28,
                29,
                30,
                31,
                32,
                33,
            ]
        if hand_infos_to_add is not None and "score" in hand_infos_to_add:
            self.players[iplayer].hand_infos = self.players[iplayer].hand_infos[:-1] + [
                hand_info,
                self.players[iplayer].hand_infos[-1],
            ]
        else:
            self.players[iplayer].hand_infos.append(hand_info)

    def add_late_hand_info_to_player(self, iplayer, late_hand_infos_to_add=None):

        HAND_TILE_INFO_DIMENSION = 22
        MELD_INFO_DIMENSION = 9
        ROUND_INFO_DIMENSION = 55
        HAND_INPUT_DIMENSION = 593
        HAND_DATA_DIMENSION = 879
        assert (
            HAND_INPUT_DIMENSION
            == 4
            + 1
            + 14 * HAND_TILE_INFO_DIMENSION
            + 1
            + 4 * MELD_INFO_DIMENSION
            + ROUND_INFO_DIMENSION
            + NUM_TILE_TYPE
            + 4 * NUM_TILE_TYPE
            + 14
            + 4
        )

        hand_info = self.players[iplayer].hand_infos[-1]
        hand_type = np.array(
            hand_info[
                4 + 1 : 4 + 1 + 14 * HAND_TILE_INFO_DIMENSION : HAND_TILE_INFO_DIMENSION
            ]
        )
        assert len(hand_type) == 14

        it = HAND_INPUT_DIMENSION
        it += 1  # tile index cannot be changed.
        if "tsumo_done" in late_hand_infos_to_add:
            assert hand_info[it] == 0
            hand_info[it] = 1
        it += 1
        if "ron_done" in late_hand_infos_to_add:
            agari_tile = late_hand_infos_to_add["ron_done"]
            agari_tile_type = agari_tile // 4
            for index in np.where(hand_type == agari_tile_type)[0]:
                assert hand_info[it + index * 5 + 2] == 0
                hand_info[it + index * 5 + 2] = 1
            if agari_tile_type < 27 and agari_tile_type % 9 > 0:
                for index in np.where(hand_type == agari_tile_type - 1)[0]:
                    assert hand_info[it + index * 5 + 3] == 0
                    hand_info[it + index * 5 + 3] = 1
            if agari_tile_type < 27 and agari_tile_type % 9 > 1:
                for index in np.where(hand_type == agari_tile_type - 2)[0]:
                    assert hand_info[it + index * 5 + 4] == 0
                    hand_info[it + index * 5 + 4] = 1
            if agari_tile_type < 27 and agari_tile_type % 9 < 8:
                for index in np.where(hand_type == agari_tile_type + 1)[0]:
                    assert hand_info[it + index * 5 + 1] == 0
                    hand_info[it + index * 5 + 1] = 1
            if agari_tile_type < 27 and agari_tile_type % 9 < 7:
                for index in np.where(hand_type == agari_tile_type + 2)[0]:
                    assert hand_info[it + index * 5 + 0] == 0
                    hand_info[it + index * 5 + 0] = 1
        it += 14 * 5
        if "chi_done" in late_hand_infos_to_add:
            _, meld_called, meld_tiles = late_hand_infos_to_add["chi_done"]
            if meld_called == 0:  # [tile, tile1, tile2]
                tile1 = meld_tiles[1]
                tile2 = meld_tiles[2]
                index1 = 1
                index2 = 0
            elif meld_called == 1:  # [tile1, tile, tile2]
                tile1 = meld_tiles[0]
                tile2 = meld_tiles[2]
                index1 = 2
                index2 = 1
            else:
                assert meld_called == 2  # [tile1, tile2, tile]
                tile1 = meld_tiles[0]
                tile2 = meld_tiles[1]
                index1 = 3
                index2 = 2
            for index in np.where(hand_type == tile1 // 4)[0]:
                assert hand_info[it + index * 4 + index1] == 0
                hand_info[it + index * 4 + index1] = 1
            for index in np.where(hand_type == tile2 // 4)[0]:
                assert hand_info[it + index * 4 + index2] == 0
                hand_info[it + index * 4 + index2] = 1
        if "chi_remove" in late_hand_infos_to_add:
            hand_info[it : it + 14 * 4] = [-1] * (14 * 4)
        it += 14 * 4
        if "pon_done" in late_hand_infos_to_add:
            _, _, meld_tiles = late_hand_infos_to_add["pon_done"]
            for index in np.where(hand_type == meld_tiles[0] // 4)[0]:
                assert hand_info[it + index] == 0
                hand_info[it + index] = 1
        if "pon_remove" in late_hand_infos_to_add:
            hand_info[it : it + 14] = [-1] * 14
        it += 14
        if "chakan_done" in late_hand_infos_to_add:
            _, _, meld_tiles = late_hand_infos_to_add["chakan_done"]
            for index in np.where(hand_type == meld_tiles[0] // 4)[0]:
                assert hand_info[it + index] == 0
                hand_info[it + index] = 1
        it += 14
        if "daiminkan_done" in late_hand_infos_to_add:
            _, _, meld_tiles = late_hand_infos_to_add["daiminkan_done"]
            for index in np.where(hand_type == meld_tiles[0] // 4)[0]:
                assert hand_info[it + index] == 0
                hand_info[it + index] = 1
        if "daiminkan_remove" in late_hand_infos_to_add:
            hand_info[it : it + 14] = [-1] * 14
        it += 14
        if "ankan_done" in late_hand_infos_to_add:
            _, _, meld_tiles = late_hand_infos_to_add["ankan_done"]
            for index in np.where(hand_type == meld_tiles[0] // 4)[0]:
                assert hand_info[it + index] == 0
                hand_info[it + index] = 1
        it += 14
        if "yao9_done" in late_hand_infos_to_add:
            assert hand_info[it] == 0
            hand_info[it] = 1
        it += 1
        #    mean_score = late_hand_infos_to_add['score']
        #    assert(hand_info[it] == 0)
        #    hand_info[it] = mean_score
        it += 1  # No late data for score
        if "reach" in late_hand_infos_to_add:
            selected_tile, do_reach = late_hand_infos_to_add["reach"]
            for index in np.where(hand_type == selected_tile // 4)[0]:
                assert hand_info[it + index] == -1
                hand_info[it + index] = int(do_reach)
        it += 14
        if "chi_ed" in late_hand_infos_to_add:
            selected_tile, chi_type = late_hand_infos_to_add["chi_ed"]
            for index in np.where(hand_type == selected_tile // 4)[0]:
                assert hand_info[it + index * 3 + chi_type] == 0
                hand_info[it + index * 3 + chi_type] = 1
        it += 14 * 3
        if "pon_ed" in late_hand_infos_to_add:
            selected_tile, pon_by_who = late_hand_infos_to_add["pon_ed"]
            for index in np.where(hand_type == selected_tile // 4)[0]:
                j = (pon_by_who - iplayer) % self.num_player - 1
                assert j >= 0
                assert hand_info[it + index * 3 + j] == 0
                hand_info[it + index * 3 + j] = 1
        it += 14 * 3
        if "next_tile" in late_hand_infos_to_add:
            next_tile = late_hand_infos_to_add["next_tile"]
            assert hand_info[HAND_INPUT_DIMENSION] >= 0  # selected tile
            assert next_tile // 4 < NUM_TILE_TYPE
            hand_info[it] = next_tile // 4
        it += 1
        it += 1  # connection info
        assert it == HAND_DATA_DIMENSION

        if np.all(
            np.array(hand_info[HAND_INPUT_DIMENSION : HAND_DATA_DIMENSION - 1]) == -1
        ):
            del self.players[iplayer].hand_infos[-1]

    def add_thrown_info_to_player(self, iplayer, jplayer, thrown_tile):

        THROWN_TILE_INFO_DIMENSION = 15
        MELD_INFO_DIMENSION = 9
        ROUND_INFO_DIMENSION = 55
        THROWN_DATA_DIMENSION = 459

        tile_info = self.acquire_player_tile_info(iplayer, thrown_tile, tile_num=None)
        is_tsumo_giri = self.players[iplayer].is_tsumo_giri
        self.players[iplayer].last_tsumo_giri = is_tsumo_giri
        last_meld = 55
        if self.players[iplayer].last_chi >= 0:
            last_chi = self.players[iplayer].last_chi
            assert self.players[iplayer].last_pon == -1
            last_meld = (last_chi // 9) * 7 + (last_chi % 9)
            assert last_meld < 21
        if self.players[iplayer].last_pon >= 0:
            last_pon = self.players[iplayer].last_pon
            assert self.players[iplayer].last_chi == -1
            last_meld = 21 + last_pon
            assert last_meld < 55
        tile_info.append(int(is_tsumo_giri))
        tile_info.append(last_meld)  # 13

        (
            melds_info,
            mask_melds_info,
            round_info,
            safe_tile_type_info,
            is_tenpai,
            waiting_type,
            scores,
            my_hand,
            remain_tile_type_infos,
            opponent_hand,
        ) = (None, None, None, None, None, None, None, None, None, None)
        mask_melds_info = self.acquire_player_mask_melds_info(iplayer)
        if self.play_mode == "log_play":
            melds_info = self.acquire_player_cum_melds_info(iplayer)
            round_info = self.acquire_round_info(iplayer)  # 53
            if is_tsumo_giri:
                safe_tile_type_info = self.acquire_player_furiten_info(
                    iplayer, use_temp_furiten=True
                )
            else:
                safe_tile_type_info = self.acquire_player_furiten_info(
                    iplayer, use_temp_furiten=False
                )

            is_tenpai = self.check_player_is_tenpai(iplayer)
            if self.players[iplayer].is_ready_to_reach:
                assert is_tenpai
            waiting_type = [0] * NUM_TILE_TYPE  # 34
            scores = [-1] * NUM_TILE_TYPE  # 34
            for tile_type, score in zip(
                self.players[iplayer].waiting_type, self.players[iplayer].waiting_score
            ):
                waiting_type[tile_type] = 1
                scores[tile_type] = score

            my_hand = [0] * NUM_TILE_TYPE
            for tile in self.players[iplayer].hand[:]:
                my_hand[tile // 4] += 1

            remain_tile_type_infos = []  # 34 * 4
            for kplayer in range(self.num_player):
                remain_tile_type_infos.append(self.acquire_remain_info(kplayer))
            opponent_hand = [0] * NUM_TILE_TYPE
            for tile in self.players[jplayer].hand[:]:
                opponent_hand[tile // 4] += 1

        thrown_info = []
        thrown_info += tile_info
        if self.play_mode == "log_play":
            thrown_info.append(len(melds_info))
            for meld_info in melds_info:
                thrown_info += meld_info
            thrown_info += [0] * ((8 - len(melds_info)) * MELD_INFO_DIMENSION)
            thrown_info += mask_melds_info
            thrown_info += [0] * (8 - len(mask_melds_info))
            thrown_info += round_info
            thrown_info += safe_tile_type_info
            thrown_info.append(int(is_tenpai))
            thrown_info += waiting_type
            thrown_info += scores
            thrown_info += my_hand
            thrown_info.append(jplayer)
            for remain_tile_type_info in remain_tile_type_infos:
                thrown_info += remain_tile_type_info
            assert len(remain_tile_type_infos) == 4
            thrown_info += opponent_hand
        else:
            thrown_info.append(len(mask_melds_info))
            thrown_info += mask_melds_info
            thrown_info += [0] * (8 - len(mask_melds_info))

        if self.play_mode == "log_play":
            assert len(thrown_info) == (
                THROWN_TILE_INFO_DIMENSION
                + 1
                + 8 * MELD_INFO_DIMENSION
                + 8
                + ROUND_INFO_DIMENSION
                + NUM_TILE_TYPE
                + 1
                + NUM_TILE_TYPE
                + NUM_TILE_TYPE
                + NUM_TILE_TYPE
                + 1
                + 4 * NUM_TILE_TYPE
                + NUM_TILE_TYPE
            )
            assert len(thrown_info) == THROWN_DATA_DIMENSION
        else:
            assert len(thrown_info) == THROWN_TILE_INFO_DIMENSION + 1 + 8

        self.players[iplayer].thrown_infos.append(np.copy(thrown_info))

    def add_agari_info(self, iplayer):
        agari_info = []
        agari_info.append(
            int(
                self.players[iplayer].is_agari and self.players[iplayer].is_agari_by_who
            )
        )  # tsumo
        agari_info.append(
            int(
                self.players[iplayer].is_agari
                and not self.players[iplayer].is_agari_by_who
            )
        )  # ron
        agari_info.append(
            int(
                not self.players[iplayer].is_agari
                and self.players[iplayer].is_agari_by_who
            )
        )  # lose
        agari_info.append(self.players[iplayer].agari_score)  # score
        agari_info.append(len(self.players[iplayer].thrown))

        argsort = np.argsort(-self.player_scores)  # argsort[0] is top
        assert len(np.where(argsort == iplayer)[0]) == 1
        agari_info.append(np.where(argsort == iplayer)[0][0])  # rank, later added
        assert len(agari_info) == 6
        assert len(self.players[iplayer].agari_infos) == 0
        self.players[iplayer].agari_infos.append(agari_info)
