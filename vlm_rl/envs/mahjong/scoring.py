"""Win decomposition, fu, yaku, and payments. Adapted from japanese-mahjong-ai (268cf7a)."""

import numpy as np

from .constants import NUM_STARTING_HAND_TILE, NUM_TILE_TYPE


class Scoring:
    def compute_agari_availables(self, iplayer, agari_from_who, agari_tile, agari_type):
        agari_availables = []
        if agari_tile // 4 not in self.players[iplayer].waiting_type:
            return agari_availables
        if agari_type in ["ron", "chakan"]:
            self.players[iplayer].hand.append(agari_tile)
        value, fu, _agari, yaku_style, yaku_values, yaku_types = (
            self.compute_best_agari(iplayer, agari_tile, agari_type)
        )
        if value > 0:
            basic_score, _ = self.compute_basic_score(value, fu)
            agari_availables.append(
                (agari_from_who, basic_score, fu, yaku_style, yaku_types, yaku_values)
            )
        if agari_type in ["ron", "chakan"]:
            del self.players[iplayer].hand[-1]
        return agari_availables

    def compute_round_wind_tile_type(self):
        return 27 + self.current_round // self.num_player

    def compute_player_wind_tile_type(self, iplayer):
        return 27 + (iplayer - self.oya) % self.num_player

    @staticmethod
    def compute_dora_tile_type(tile):
        tile_type = tile // 4
        if tile_type < 9:
            return (tile_type + 1) % 9
        elif tile_type < 2 * 9:
            return (tile_type + 1) % 9 + 9
        elif tile_type < 3 * 9:
            return (tile_type + 1) % 9 + 2 * 9
        elif tile_type < 31:
            return (tile_type - 26) % 4 + 27
        else:
            return (tile_type - 30) % 3 + 31

    def compute_player_dora_num(self, iplayer):
        hand = np.array([t for t in self.players[iplayer].hand])
        flatten_meld = np.array(
            [
                t
                for meld in self.players[iplayer].chis
                + self.players[iplayer].pons
                + self.players[iplayer].daiminkans
                + self.players[iplayer].chakans
                + self.players[iplayer].ankans
                for t in meld
            ]
        )
        num_dora = 0
        for dora in self.doras:
            num_dora += np.sum(hand // 4 == dora) + np.sum(flatten_meld // 4 == dora)
        num_uradora = 0
        for uradora in self.uradoras:
            num_uradora += np.sum(hand // 4 == uradora) + np.sum(
                flatten_meld // 4 == uradora
            )
        num_akadora = 0
        for akadora in self.akadoras:
            num_akadora += np.sum(hand == akadora) + np.sum(flatten_meld == akadora)
        return num_dora, num_uradora, num_akadora

    def compute_value(self, yaku_style, yaku_values):
        if yaku_style == "yaku":
            return min(int(np.sum(yaku_values)), 13)
        else:
            assert yaku_style == "yakuman"
            return int(np.sum(yaku_values))

    def compute_best_agari(self, iplayer, agari_tile, agari_type):
        best_value = 0
        best_value_sum = 0
        best_fu = 0
        best_yaku_style = "yaku"
        best_agari, best_yaku_values, best_yaku_types = (None, None, None)

        agaris = self.acquire_agaris(iplayer)
        assert len(agaris) > 0
        for agari_init in agaris:
            yaku_style_basic, yaku_values_basic, yaku_types_basic = (None, None, None)
            yaku_style_pinfu, yaku_values_pinfu, yaku_types_pinfu = (None, None, None)
            machi_types, machi_indices = self.compute_machi_types(
                iplayer, agari_tile, agari_init
            )
            for machi_type, machi_index in zip(machi_types, machi_indices):
                if machi_type == 1 and agari_type in [
                    "ron",
                    "chakan",
                ]:  # move ankou to minkou
                    heads, ankous, minkous, schunzs = agari_init
                    ankous = ankous[:]
                    minkous = [ankous[machi_index]]
                    del ankous[machi_index]
                    agari = (heads, ankous, minkous, schunzs)
                else:
                    agari = agari_init

                fu = self.compute_fu(iplayer, agari_type, agari, machi_type)

                if self.check_player_is_menzen(iplayer) and (
                    (agari_type in ["tsumo", "rinshan_tsumo"] and fu == 20)
                    or (agari_type in ["ron", "chakan"] and fu == 30)
                ):  # pinfu
                    assert machi_type == 0
                    if yaku_style_pinfu is None:  # compute value for pinfu
                        yaku_style_pinfu, yaku_values_pinfu, yaku_types_pinfu = (
                            self.compute_yakus(
                                iplayer, agari_tile, agari_type, agari, machi_type
                            )
                        )
                        assert yaku_style_pinfu == "yakuman" or 7 in yaku_types_pinfu
                    yaku_style, yaku_values, yaku_types = (
                        yaku_style_pinfu,
                        yaku_values_pinfu,
                        yaku_types_pinfu,
                    )
                elif machi_type == 1 and agari_type in [
                    "ron",
                    "chakan",
                ]:  # move ankou to minkou
                    yaku_style, yaku_values, yaku_types = self.compute_yakus(
                        iplayer, agari_tile, agari_type, agari, machi_type
                    )  # should re-compute value
                else:  # no effect of machi type
                    if yaku_style_basic is None:  # compute value
                        yaku_style_basic, yaku_values_basic, yaku_types_basic = (
                            self.compute_yakus(
                                iplayer, agari_tile, agari_type, agari, machi_type
                            )
                        )
                    yaku_style, yaku_values, yaku_types = (
                        yaku_style_basic,
                        yaku_values_basic,
                        yaku_types_basic,
                    )

                value = self.compute_value(yaku_style, yaku_values)
                if yaku_style == "yakuman":
                    # Decompositions arrive in tile order. Three consecutive
                    # triplets may also form three runs, losing suuankou while
                    # retaining another yakuman such as chihou.
                    if best_yaku_style != "yakuman" or (value, fu) >= (
                        best_value,
                        best_fu,
                    ):
                        best_yaku_style = "yakuman"
                        (
                            best_value,
                            best_fu,
                            best_agari,
                            best_yaku_values,
                            best_yaku_types,
                        ) = (value, fu, agari, yaku_values, yaku_types)
                elif best_yaku_style == "yaku":
                    value_sum = np.sum(yaku_values)
                    if best_yaku_style == "yaku" and (
                        value_sum > best_value_sum
                        or (value_sum == best_value_sum and fu >= best_fu)
                    ):
                        (
                            best_value,
                            best_fu,
                            best_agari,
                            best_yaku_values,
                            best_yaku_types,
                        ) = (value, fu, agari, yaku_values, yaku_types)
                        best_value_sum = np.sum(best_yaku_values)

        return (
            best_value,
            best_fu,
            best_agari,
            best_yaku_style,
            best_yaku_values,
            best_yaku_types,
        )

    def compute_basic_score(self, value, fu):
        if value == 0:
            return 0, -1
        if value <= 4:
            raw = fu * (2 ** (value + 2)) / 100.0
            return (20.0, 1) if raw > 20 else (raw, 0)
        for limit, (max_han, score) in enumerate(
            ((5, 20.0), (7, 30.0), (10, 40.0), (12, 60.0)), 1
        ):
            if value <= max_han:
                return score, limit
        assert value % 13 == 0
        return 80.0 * (value // 13), 5

    def compute_score(
        self, iplayer, agari_from_who, basic_score, use_sticks, *, pao_base=None
    ):
        """Settle in units of 100 points, including split liability and honba."""
        liable = self.players[iplayer].pao_who
        if liable >= 0 and pao_base is not None and pao_base < basic_score:
            usual = self._payments(
                iplayer, agari_from_who, basic_score - pao_base, False, -1
            )
            return usual + self._payments(
                iplayer, agari_from_who, pao_base, use_sticks, liable
            )
        return self._payments(iplayer, agari_from_who, basic_score, use_sticks, liable)

    def _payments(self, iplayer, agari_from_who, basic_score, use_sticks, liable):
        payers = {p for p in (agari_from_who, liable) if p >= 0 and p != iplayer}
        amounts = np.zeros(4, dtype=int)
        dealer_won = iplayer == self.oya
        if payers:
            multiplier = (6 if dealer_won else 4) // len(payers)
            amounts[list(payers)] = int(np.ceil(basic_score * multiplier))
        else:
            for seat in range(4):
                if seat != iplayer:
                    factor = 2 if dealer_won or seat == self.oya else 1
                    amounts[seat] = int(np.ceil(basic_score * factor))
        if use_sticks:
            if payers:
                amounts[liable if liable >= 0 else agari_from_who] += 3 * self.combo
            else:
                amounts += self.combo
                amounts[iplayer] = 0
        amounts[iplayer] = -sum(amounts) - (10 * self.reach_stick if use_sticks else 0)
        return -amounts

    def compute_machi_types(self, iplayer, agari_tile, agari):
        # machi_type : ryanmen, shanpon, penchan, kanchan, tanki
        # machi index means which shape is filled.

        agari_tile_type = agari_tile // 4

        machi_types = []
        machi_indices = []

        heads, ankous, minkous, schunzs = agari
        assert len(minkous) == 0

        if len(heads) == 7 or len(heads) == 13:
            machi_types.append(4)
            machi_indices.append(0)
            return machi_types, machi_indices

        if heads[0][0] == agari_tile_type:
            machi_types.append(4)
            machi_indices.append(0)

        for iankou, ankou in enumerate(ankous):
            if ankou[0] == agari_tile_type:
                machi_types.append(1)
                machi_indices.append(iankou)
                # In this case with agari_type == 'ron', we must temporarily remove ankou.

        for ischunz, schunz in enumerate(schunzs):
            if schunz[0] == agari_tile_type:
                if agari_tile_type % 9 != 6:
                    machi_types.append(0)
                    machi_indices.append(ischunz)
                else:
                    machi_types.append(2)
                    machi_indices.append(ischunz)
            elif schunz[2] == agari_tile_type:
                if agari_tile_type % 9 != 2:
                    machi_types.append(0)
                    machi_indices.append(ischunz)
                else:
                    machi_types.append(2)
                    machi_indices.append(ischunz)
            elif schunz[1] == agari_tile_type:
                machi_types.append(3)
                machi_indices.append(ischunz)

        return machi_types, machi_indices

    def compute_fu(self, iplayer, agari_type, agari, machi_type):
        # agari_type = 'ron', 'tsumo', 'rinshan_tsumo', or 'chakan'
        # machi_type : ryanmen, shanpon, penchan, kanchan, tanki
        pons = [[t // 4 for t in pon] for pon in self.players[iplayer].pons]
        minkans = [
            [t // 4 for t in minkan]
            for minkan in self.players[iplayer].daiminkans
            + self.players[iplayer].chakans
        ]
        ankans = [[t // 4 for t in ankan] for ankan in self.players[iplayer].ankans]

        heads, ankous, minkous, _schunzs = agari  # schunzs not used
        minkous = minkous + pons

        round_wind_tile_type = self.compute_round_wind_tile_type()
        player_wind_tile_type = self.compute_player_wind_tile_type(iplayer)

        is_menzen = self.check_player_is_menzen(iplayer)

        fu = 20
        if len(heads) == 13:  # kokushi
            fu = 0
            return fu
        if len(heads) == 7:  # chiitoi
            fu = 25
            return fu
        if machi_type >= 2:
            fu += 2

        if heads[0][0] >= 31:
            fu += 2
        if heads[0][0] == round_wind_tile_type:
            fu += 2
        if heads[0][0] == player_wind_tile_type:
            fu += 2

        for minkou in minkous:
            tile_type = minkou[0]
            if tile_type < 3 * 9 and tile_type % 9 >= 1 and tile_type % 9 <= 7:
                fu += 2
            else:
                fu += 4
        for ankou in ankous:
            tile_type = ankou[0]
            if tile_type < 3 * 9 and tile_type % 9 >= 1 and tile_type % 9 <= 7:
                fu += 4
            else:
                fu += 8
        for minkan in minkans:
            tile_type = minkan[0]
            if tile_type < 3 * 9 and tile_type % 9 >= 1 and tile_type % 9 <= 7:
                fu += 8
            else:
                fu += 16
        for ankan in ankans:
            tile_type = ankan[0]
            if tile_type < 3 * 9 and tile_type % 9 >= 1 and tile_type % 9 <= 7:
                fu += 16
            else:
                fu += 32

        if (
            agari_type in ["tsumo", "rinshan_tsumo"] and fu > 20
        ):  # pinfu, case of tenhou?
            fu += 2
        elif agari_type in ["ron", "chakan"] and is_menzen:  # menzen ron
            fu += 10

        fu = int(10 * np.ceil(float(fu) / 10.0))

        if not is_menzen and fu == 20:  # kuipin
            fu = 30
        return fu

    def compute_yakus(self, iplayer, agari_tile, agari_type, agari, machi_type):
        """
        # value 1
        'mentsumo', 'riichi', 'ippatsu', 'chakan', 'rinshan kaihou',
        'haitei raoyue', 'houtei raoyui', 'pinfu', 'tanyao', 'iipeiko',
        # seat winds
        'ton', 'nan', 'xia', 'pei',
        # round winds
        'ton', 'nan', 'xia', 'pei', 'haku', 'hatsu', 'chun',
        # value 2
        'daburu riichi', 'chiitoitsu', 'chanta', 'ittsu', 'sanshoku doujun', 'sanshoku doukou',
        'sankantsu', 'toitoi', 'sanankou', 'shousangen', 'honroutou',
        # value 3
        'ryanpeikou', 'junchan', 'honitsu',
        # value 6
        'chinitsu',
        # mangan
        'renhou',
        # yakuman
        'tenhou', 'chihou', 'daisangen', 'suuankou', 'suuankou tanki', 'tsuuiisou', 'ryuuiisou',
        'chinroutou', 'chuuren pouto', 'chuuren pouto 9-wait', 'kokushi musou', 'kokushi musou 13-wait',
        'daisuushi', 'shousuushi', 'suukantsu',
        # dora
        'dora', 'uradora', 'akadora',
        """

        chis = [[t // 4 for t in chi] for chi in self.players[iplayer].chis]
        pons = [[t // 4 for t in pon] for pon in self.players[iplayer].pons]
        minkans = [
            [t // 4 for t in minkan]
            for minkan in self.players[iplayer].daiminkans
            + self.players[iplayer].chakans
        ]
        ankans = [[t // 4 for t in ankan] for ankan in self.players[iplayer].ankans]

        heads, ankous, minkous, schunzs = agari
        schunzs = schunzs + chis
        minkous = minkous + pons

        heads_first = [head[0] for head in heads]
        schunzs_first = sorted([schunz[0] for schunz in schunzs])
        kous_first = [kou[0] for kou in minkous + ankous]
        kans_first = [kan[0] for kan in minkans + ankans]

        tile_type_keep_nums = np.zeros((NUM_TILE_TYPE,), dtype="int32")
        if len(heads) != 13:  # kokushi is exception
            for tile_type in heads_first:
                tile_type_keep_nums[tile_type] += 2
            for tile_type in schunzs_first:
                tile_type_keep_nums[tile_type : tile_type + 3] += 1
            for tile_type in kous_first:
                tile_type_keep_nums[tile_type] += 3
            for tile_type in kans_first:
                tile_type_keep_nums[tile_type] += 4
        else:
            for head in heads:
                tile_type_keep_nums[head[0]] += len(head)
        player_tile_num = np.sum(tile_type_keep_nums)

        # Last tile locates at the end.
        agari_tile_type = agari_tile // 4

        is_tsumo = agari_type in ["tsumo", "rinshan_tsumo"]
        is_rinshan = agari_type == "rinshan_tsumo"
        is_chakan = agari_type == "chakan"
        is_chin = iplayer == self.oya
        is_first = self.players[iplayer].is_first
        is_menzen = self.check_player_is_menzen(iplayer)
        is_not_called = self.check_player_is_not_called(iplayer)
        is_reached = self.players[iplayer].is_reached
        is_double_reached = self.players[iplayer].is_double_reached
        is_ippatsu = self.players[iplayer].is_ippatsu
        is_haitei = self.remain_tile_num == 0

        round_wind_tile_type = self.compute_round_wind_tile_type()
        player_wind_tile_type = self.compute_player_wind_tile_type(iplayer)

        yaku_values = []
        yaku_types = []

        # yakuman
        #'tenhou', 'chihou', 'daisangen', 'suuankou', 'suuankou tanki', 'tsuuiisou', 'ryuuiisou',
        #'chinroutou', 'chuuren pouto', 'chuuren pouto 9-wait', 'kokushi musou', 'kokushi musou 13-wait',
        #'daisuushi', 'shousuushi', 'suukantsu',

        if is_chin and is_first and is_tsumo:  # tenhou
            yaku_values.append(13)
            yaku_types.append(37)

        if not is_chin and is_first and is_tsumo:  # chihou
            yaku_values.append(13)
            yaku_types.append(38)

        if (
            tile_type_keep_nums[31] >= 3
            and tile_type_keep_nums[32] >= 3
            and tile_type_keep_nums[33] >= 3
        ):  # daisangen
            yaku_values.append(13)
            yaku_types.append(39)

        if len(ankous) + len(ankans) == 4:  # suuankou
            if tile_type_keep_nums[agari_tile_type] == 2:  # suuankou tanki
                yaku_values.append(13)  # not double yakuman in tenhou
                yaku_types.append(41)
            else:
                yaku_values.append(13)  # suuankou
                yaku_types.append(40)

        if np.sum(tile_type_keep_nums[27:34]) == player_tile_num:  # tsuuiisou
            yaku_values.append(13)
            yaku_types.append(42)

        if (
            tile_type_keep_nums[19]
            + tile_type_keep_nums[20]
            + tile_type_keep_nums[21]
            + tile_type_keep_nums[23]
            + tile_type_keep_nums[25]
            + tile_type_keep_nums[32]
            == player_tile_num
        ):  # ryuuiisou, allow hatsu
            yaku_values.append(13)
            yaku_types.append(43)

        if (
            tile_type_keep_nums[0]
            + tile_type_keep_nums[8]
            + tile_type_keep_nums[9]
            + tile_type_keep_nums[17]
            + tile_type_keep_nums[18]
            + tile_type_keep_nums[26]
            == player_tile_num
        ):  # chinroutou
            yaku_values.append(13)
            yaku_types.append(44)

        for it in range(3):
            if (
                is_not_called
                and np.all(tile_type_keep_nums[9 * it + 1 : 9 * (it + 1) - 1] >= 1)
                and tile_type_keep_nums[9 * it] >= 3
                and tile_type_keep_nums[9 * (it + 1) - 1] >= 3
            ):
                if (
                    (agari_tile_type == 9 * it or agari_tile_type == 9 * (it + 1) - 1)
                    and tile_type_keep_nums[agari_tile_type] == 4
                ) or (
                    (9 * it + 1 <= agari_tile_type < 9 * (it + 1) - 1)
                    and tile_type_keep_nums[agari_tile_type] == 2
                ):  # chuuren pouto 9-wait
                    yaku_values.append(13)  # not double yakuman in tenhou
                    yaku_types.append(46)
                else:  # chuuren pouto
                    yaku_values.append(13)
                    yaku_types.append(45)

        if len(heads) == 13:
            if tile_type_keep_nums[agari_tile_type] == 2:  # kokushi musou 13-wait
                yaku_values.append(13)  # not double yakuman in tenhou
                yaku_types.append(48)
            else:  # kokushi musou
                yaku_values.append(13)
                yaku_types.append(47)

        if np.all(tile_type_keep_nums[27:31] >= 3):  # daisuushi
            yaku_values.append(13)  # not double yakuman in tenhou
            yaku_types.append(49)
        elif len(heads) == 1 and np.all(tile_type_keep_nums[27:31] >= 2):  # shousuushi
            yaku_values.append(13)
            yaku_types.append(50)

        if len(ankans) + len(minkans) == 4:  # suukantsu
            yaku_values.append(13)
            yaku_types.append(51)

        if len(yaku_values) > 0:  # yakuman
            if self.rules.double_yakuman:
                if 37 in yaku_types:
                    # The dealer's initial heavenly hand can use the most
                    # valuable winning tile for a tanki, 9- or 13-sided wait.
                    best_wait = {40: 41, 45: 46, 47: 48}
                    yaku_types = [best_wait.get(k, k) for k in yaku_types]
                yaku_values = [26 if k in (41, 46, 48, 49) else 13 for k in yaku_types]
            yaku_style = "yakuman"
            return yaku_style, yaku_values, yaku_types

        # value 1
        #'mentsumo', 'riichi', 'ippatsu', 'chakan', 'rinshan kaihou',
        #'haitei raoyue', 'houtei raoyui', 'pinfu', 'tanyao', 'iipeiko',

        if is_menzen and is_tsumo:  # mentsumo
            yaku_values.append(1)
            yaku_types.append(0)

        if is_reached and not is_double_reached:  # riichi
            yaku_values.append(1)
            yaku_types.append(1)

        if is_reached and is_ippatsu:  # ippatsu
            yaku_values.append(1)
            yaku_types.append(2)

        if is_chakan:  # chakan
            yaku_values.append(1)
            yaku_types.append(3)

        if is_rinshan:  # rinshan kaihou
            yaku_values.append(1)
            yaku_types.append(4)

        if is_haitei and is_tsumo and not is_rinshan:  # haitei raoyue
            yaku_values.append(1)
            yaku_types.append(5)

        if is_haitei and not is_tsumo:  # haitei raoyui
            yaku_values.append(1)
            yaku_types.append(6)

        if (
            is_menzen
            and len(schunzs) == 4
            and heads[0][0] <= 30
            and heads[0][0] != round_wind_tile_type
            and heads[0][0] != player_wind_tile_type
            and machi_type == 0
        ):  # pinfu
            yaku_values.append(1)
            yaku_types.append(7)

        if (
            np.sum(tile_type_keep_nums[1:8])
            + np.sum(tile_type_keep_nums[10:17])
            + np.sum(tile_type_keep_nums[19:26])
            == player_tile_num
        ) and (self.allow_kuitan or is_menzen):  # tanyao
            yaku_values.append(1)
            yaku_types.append(8)

        # iipeiko for later

        # seat winds
        #'ton', 'nan', 'xia', 'pei',
        # round winds
        #'ton', 'nan', 'xia', 'pei', 'haku', 'hatsu', 'chun',

        for tile_type in kous_first + kans_first:
            if tile_type == player_wind_tile_type:  # seat winds
                yaku_values.append(1)
                yaku_types.append(10 + tile_type - 27)
            if tile_type == round_wind_tile_type:  # round winds
                yaku_values.append(1)
                yaku_types.append(14 + tile_type - 27)
            if tile_type >= 31:  # dragon tiles
                yaku_values.append(1)
                yaku_types.append(18 + tile_type - 31)

        # value 2
        #'daburu riichi', 'chiitoitsu', 'chanta', 'ittsu', 'sanshoku doujun', 'sanshoku doukou',
        #'sankantsu', 'toitoi', 'sanankou', 'shousangen', 'honroutou',

        if is_double_reached:  # daburu riichi
            yaku_values.append(2)
            yaku_types.append(21)

        if len(heads) == 7:  # chiitoitsu
            yaku_values.append(2)
            yaku_types.append(22)

        # chanta for later

        for it in range(3):
            if (
                9 * it in schunzs_first
                and 9 * it + 3 in schunzs_first
                and 9 * it + 6 in schunzs_first
            ):  # ittsu
                if is_menzen:
                    yaku_values.append(2)
                    yaku_types.append(24)
                else:
                    yaku_values.append(1)
                    yaku_types.append(24)

        for i in range(7):
            if (
                i in schunzs_first
                and i + 9 in schunzs_first
                and i + 2 * 9 in schunzs_first
            ):  # sanshoku doujun
                if is_menzen:
                    yaku_values.append(2)
                    yaku_types.append(25)
                else:
                    yaku_values.append(1)
                    yaku_types.append(25)

        for i in range(9):
            if (
                i in kous_first + kans_first
                and i + 9 in kous_first + kans_first
                and i + 2 * 9 in kous_first + kans_first
            ):  # sanshoku doukou
                yaku_values.append(2)
                yaku_types.append(26)

        if len(ankans) + len(minkans) == 3:  # sankantsu
            yaku_values.append(2)
            yaku_types.append(27)

        if len(ankous) + len(minkous) + len(ankans) + len(minkans) == 4:  # toitoi
            yaku_values.append(2)
            yaku_types.append(28)

        if len(ankous) + len(ankans) == 3:  # sanankou
            yaku_values.append(2)
            yaku_types.append(29)

        if len(heads) == 1 and np.all(tile_type_keep_nums[31:34] >= 2):  # shousangen
            yaku_values.append(2)
            yaku_types.append(30)

        honroutou_flag = False
        if (
            tile_type_keep_nums[0]
            + tile_type_keep_nums[8]
            + tile_type_keep_nums[9]
            + tile_type_keep_nums[17]
            + tile_type_keep_nums[18]
            + tile_type_keep_nums[26]
            + sum(tile_type_keep_nums[27:34])
            == player_tile_num
        ):  # honroutou
            honroutou_flag = True
            yaku_values.append(2)
            yaku_types.append(31)

        # value 3
        #'ryanpeikou', 'junchan', 'honitsu',

        ryanpeikou_flag = False
        if is_menzen and (
            len(schunzs) == 4
            and schunzs_first[0] == schunzs_first[1]
            and schunzs_first[2] == schunzs_first[3]
        ):  # ryanpeikou
            ryanpeikou_flag = True
            yaku_values.append(3)
            yaku_types.append(32)

        if (
            is_menzen
            and (
                (len(schunzs) >= 2 and schunzs_first[0] == schunzs_first[1])
                or (len(schunzs) >= 3 and schunzs_first[1] == schunzs_first[2])
                or (len(schunzs) == 4 and schunzs_first[2] == schunzs_first[3])
            )
            and not ryanpeikou_flag
        ):  # iipeiko
            yaku_values.append(1)
            yaku_types.append(9)

        junchan_flag = True
        chanta_flag = True
        for i in heads_first:
            if i >= 27 or (i % 9 != 0 and i % 9 != 8):
                junchan_flag = False
            if i < 27 and (i % 9 != 0 and i % 9 != 8):
                chanta_flag = False
        for i in schunzs_first:
            if i % 9 != 0 and i % 9 != 6:
                junchan_flag = False
                chanta_flag = False
        for i in kous_first + kans_first:
            if i >= 27 or (i % 9 != 0 and i % 9 != 8):
                junchan_flag = False
            if i < 27 and (i % 9 != 0 and i % 9 != 8):
                chanta_flag = False

        if junchan_flag:  # junchan
            if is_menzen:
                yaku_values.append(3)
                yaku_types.append(33)
            else:
                yaku_values.append(2)
                yaku_types.append(33)

        if chanta_flag and not honroutou_flag and not junchan_flag:  # chanta
            if is_menzen:
                yaku_values.append(2)
                yaku_types.append(23)
            else:
                yaku_values.append(1)
                yaku_types.append(23)

        # honitsu for later

        # value 6
        #'chinitsu',

        if (
            np.sum(tile_type_keep_nums[0:9]) == player_tile_num
            or np.sum(tile_type_keep_nums[9:18]) == player_tile_num
            or np.sum(tile_type_keep_nums[18:27]) == player_tile_num
        ):
            if is_menzen:
                yaku_values.append(6)
                yaku_types.append(35)
            else:
                yaku_values.append(5)
                yaku_types.append(35)

        elif (
            np.sum(tile_type_keep_nums[0:9]) + np.sum(tile_type_keep_nums[27:34])
            == player_tile_num
            or np.sum(tile_type_keep_nums[9:18]) + np.sum(tile_type_keep_nums[27:34])
            == player_tile_num
            or np.sum(tile_type_keep_nums[18:27]) + np.sum(tile_type_keep_nums[27:34])
            == player_tile_num
        ):  # honitsu
            if is_menzen:
                yaku_values.append(3)
                yaku_types.append(34)
            else:
                yaku_values.append(2)
                yaku_types.append(34)

        # 満貫
        #'renhou',
        # renhou not allowed in tenhou

        # dora
        #'dora', 'uradora', 'akadora',

        if len(yaku_values) > 0:
            num_dora, num_uradora, num_akadora = self.compute_player_dora_num(iplayer)
            if num_dora > 0:  # dora
                yaku_values.append(num_dora)
                yaku_types.append(52)
            if is_reached and num_uradora > 0:
                yaku_values.append(num_uradora)
                yaku_types.append(53)
            if num_akadora > 0:  # akadora
                yaku_values.append(num_akadora)
                yaku_types.append(54)

        # print 'yakus : ', yaku_values, yaku_types

        yaku_style = "yaku"
        return yaku_style, yaku_values, yaku_types

    def acquire_agaris(self, iplayer):
        hand = [t // 4 for t in self.players[iplayer].hand]
        # This function is called only for tsumo and ron case.
        # Check agari
        tile_type_keep_nums = np.zeros((NUM_TILE_TYPE,), dtype="int32")
        for tile_type in hand:
            tile_type_keep_nums[tile_type] += 1
        agaris = self.acquire_agaris_from_keep_nums(tile_type_keep_nums)
        #    print(self.players[iplayer].hand)
        #    print(self.players[iplayer].waiting_type)
        assert len(agaris) > 0
        return agaris

    def acquire_agaris_from_keep_nums(self, tile_type_keep_nums, multiple_return=True):
        tile_type_keep_nums = np.copy(tile_type_keep_nums)
        agaris = []

        minkous = []  # temp minkous
        # 1. Check for kokushi, chiitoi
        if np.sum(tile_type_keep_nums) == NUM_STARTING_HAND_TILE + 1:  # No call
            # chiitoi
            flag = True
            heads = []
            for i, tile_type_keep_num in enumerate(tile_type_keep_nums):
                if tile_type_keep_num != 0 and tile_type_keep_num != 2:
                    flag = False
                    break
                elif tile_type_keep_num == 2:
                    heads.append([i, i])
            if flag:
                ankous = []
                schunzs = []
                agaris.append((heads, ankous, minkous, schunzs))

            # kokushi
            kokushi_list = [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33]
            heads = []
            flag = True
            for i in kokushi_list:
                if tile_type_keep_nums[i] == 0:
                    flag = False
                    break
                elif tile_type_keep_nums[i] == 2:
                    heads.append([i, i])
                elif tile_type_keep_nums[i] == 1:
                    heads.append([i])
                else:
                    flag = False
                    break
            if flag and len(heads) == 13:
                ankous = []
                schunzs = []
                agaris.append((heads, ankous, minkous, schunzs))
                return agaris  # No more agaris can exist

        # 2. Find candidates of head, ankous.
        head_must = None
        ankous_must = []
        for it in range(3):
            tile_walls = np.ones((13,), dtype="int")
            tile_walls[2:11] = (tile_type_keep_nums[9 * it : 9 * (it + 1)] == 0).astype(
                "int"
            )
            for i in range(9 * it, 9 * (it + 1)):
                if (
                    tile_type_keep_nums[i] > 0
                    and np.sum(tile_walls[i - 9 * it : i - 9 * it + 3]) > 0
                    and np.sum(tile_walls[i - 9 * it + 1 : i - 9 * it + 4]) > 0
                    and np.sum(tile_walls[i - 9 * it + 2 : i - 9 * it + 5]) > 0
                ):  # No schunz can be made.
                    if tile_type_keep_nums[i] == 1 or tile_type_keep_nums[i] >= 4:
                        return agaris
                    elif tile_type_keep_nums[i] == 2:
                        if head_must is not None:
                            return agaris
                        head_must = [i, i]
                    elif tile_type_keep_nums[i] == 3:
                        ankous_must.append([i, i, i])
        for i in range(27, NUM_TILE_TYPE):
            if tile_type_keep_nums[i] > 0:
                if tile_type_keep_nums[i] == 1 or tile_type_keep_nums[i] >= 4:
                    return agaris
                elif tile_type_keep_nums[i] == 2:
                    if head_must is not None:
                        return agaris
                    head_must = [i, i]
                elif tile_type_keep_nums[i] == 3:
                    ankous_must.append([i, i, i])

        # 3. Process for confirmed head, ankous.
        ankous_basic = []
        for ankou in ankous_must:
            ankous_basic.append(ankou)
            tile_type_keep_nums[ankou[0]] -= 3
        if head_must is not None:
            heads_available = [head_must]
        else:
            heads_available = [
                [i, i] for i in range(NUM_TILE_TYPE) if tile_type_keep_nums[i] >= 2
            ]

        # 4. Process for other candidates.
        for head in heads_available:
            heads = [head]
            tile_type_keep_nums[head[0]] -= 2
            assert tile_type_keep_nums[head[0]] >= 0

            ankous_available = [
                [i, i, i] for i in range(NUM_TILE_TYPE) if tile_type_keep_nums[i] >= 3
            ]
            for iankou in range(2 ** len(ankous_available)):
                flag = True
                ankous = ankous_basic[:]
                tile_type_keep_nums_temp = np.copy(tile_type_keep_nums)
                for i, ankou in enumerate(ankous_available):
                    if (iankou // 2**i) % 2 == 0:
                        ankous.append(ankou)
                        tile_type_keep_nums_temp[ankou[0]] -= 3
                        assert tile_type_keep_nums_temp[ankou[0]] >= 0

                schunzs = []
                for it in range(3):
                    idx = 9 * it
                    while idx < 9 * (it + 1) - 2:
                        if tile_type_keep_nums_temp[idx] == 0:
                            idx += 1
                        elif (
                            tile_type_keep_nums_temp[idx + 1] == 0
                            or tile_type_keep_nums_temp[idx + 2] == 0
                        ):
                            break
                        else:
                            schunz = [idx, idx + 1, idx + 2]
                            schunzs.append(schunz)
                            tile_type_keep_nums_temp[schunz[0]] -= 1
                            tile_type_keep_nums_temp[schunz[1]] -= 1
                            tile_type_keep_nums_temp[schunz[2]] -= 1
                    if np.sum(tile_type_keep_nums_temp[9 * it : 9 * (it + 1)]) > 0:
                        flag = False
                        break
                if not flag:
                    continue
                assert np.sum(tile_type_keep_nums_temp) == 0
                agaris.append((heads, ankous, minkous, schunzs))
                if not multiple_return:
                    return agaris

            tile_type_keep_nums[head[0]] += 2

        return agaris
