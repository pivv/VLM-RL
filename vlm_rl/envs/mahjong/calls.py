"""Meld generation and eligibility. Adapted from japanese-mahjong-ai (268cf7a)."""

from itertools import product

import numpy as np

from .constants import NUM_TILE_TYPE


def chi_forbidden(kind, called):
    """Kuikae blocks the called face and its opposite run extension."""
    if called == 0 and kind % 9 <= 5:
        return (kind, kind + 3)
    if called == 2 and kind % 9 >= 3:
        return (kind, kind - 3)
    return (kind,)


class Calls:
    def check_pao(self, iplayer, meld_type, meld_from_who, meld_tiles):
        if iplayer == meld_from_who:
            return False
        if meld_type in ["chakan", "ankan"]:
            return False
        if meld_tiles[0] // 4 < 27:
            return False
        kous_first = [
            kou[0] // 4
            for kou in self.players[iplayer].pons
            + self.players[iplayer].ankans
            + self.players[iplayer].daiminkans
            + self.players[iplayer].chakans
        ]
        if meld_tiles[0] // 4 < 31:
            return (
                (27 in kous_first)
                and (28 in kous_first)
                and (29 in kous_first)
                and (30 in kous_first)
            )
        else:
            return (31 in kous_first) and (32 in kous_first) and (33 in kous_first)

    def check_kaze4(self, iplayer):
        if iplayer != (self.oya - 1) % self.num_player:
            return False
        #    jplayer = (iplayer+1+j)%self.num_player
        #    print(self.players[jplayer].thrown)
        if not self.players[iplayer].is_first:
            return False
        assert len(self.players[iplayer].thrown) == 1
        if not (27 <= self.players[iplayer].thrown[0] // 4 < 31):
            return False
        for j in range(self.num_player - 1):
            jplayer = (iplayer + 1 + j) % self.num_player
            assert len(self.players[jplayer].thrown) == 1
            if (
                self.players[iplayer].thrown[0] // 4
                != self.players[jplayer].thrown[0] // 4
            ):
                return False
        return True

    def check_reach4(self):
        reach4_flag = True
        for iplayer in range(self.num_player):
            if not self.players[iplayer].is_reached:
                reach4_flag = False
                break
        return reach4_flag

    def check_kan4(self):
        num_kan = 0
        for iplayer in range(self.num_player):
            player_num_kan = (
                len(self.players[iplayer].daiminkans)
                + len(self.players[iplayer].chakans)
                + len(self.players[iplayer].ankans)
            )
            if player_num_kan == 4:
                return False
            num_kan += player_num_kan
        assert num_kan == 4
        return num_kan == 4

    def compute_nm_players(self):
        nm_players = []
        for iplayer in range(self.num_player):
            if self.check_nm(iplayer):
                nm_players.append(iplayer)
        return nm_players

    def compute_tenpai_players(self):
        tenpai_players = []
        for iplayer in range(self.num_player):
            if self.check_player_is_tenpai(iplayer):
                tenpai_players.append(iplayer)
        return tenpai_players

    def compute_nm_scores(self, nm_players):
        ryuukyoku_scores = np.zeros((self.num_player,), dtype="int")
        chin_player = self.oya
        for iplayer in nm_players:
            nm_scores = np.zeros((self.num_player,), dtype="int")
            is_chin = iplayer == self.oya
            if is_chin:
                nm_scores[:] = -40
                nm_scores[iplayer] = 120
            else:
                nm_scores[:] = -20
                nm_scores[chin_player] = -40
                nm_scores[iplayer] = 80
            ryuukyoku_scores += nm_scores
        return ryuukyoku_scores

    def compute_ryuukyoku_scores(self, tenpai_players):
        ryuukyoku_scores = np.zeros((self.num_player,), dtype="int")
        noten_players = []
        for iplayer in range(self.num_player):
            if iplayer not in tenpai_players:
                noten_players.append(iplayer)
        if len(tenpai_players) > 0 and len(noten_players) > 0:
            ryuukyoku_scores[tenpai_players] = 30 // len(tenpai_players)
            ryuukyoku_scores[noten_players] = -30 // len(noten_players)
        return ryuukyoku_scores

    def check_nm(self, iplayer):
        if self.players[iplayer].is_called_by_other:
            return False
        thrown = [t // 4 for t in self.players[iplayer].thrown]
        tile_type_keep_nums = np.zeros((NUM_TILE_TYPE,), dtype="int32")
        for tile_type in thrown:
            tile_type_keep_nums[tile_type] += 1
        kokushi_list = [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33]
        return np.sum(tile_type_keep_nums[kokushi_list]) == len(thrown)

    def check_yao9(self, iplayer):
        if not self.players[iplayer].is_first:
            return False
        hand = [t // 4 for t in self.players[iplayer].hand]
        tile_type_keep_nums = np.zeros((NUM_TILE_TYPE,), dtype="int32")
        for tile_type in hand:
            tile_type_keep_nums[tile_type] += 1
        kokushi_list = [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33]
        return np.sum(tile_type_keep_nums[kokushi_list] > 0) >= 9

    def check_reach_available(self, iplayer):
        if self.remain_tile_num < 4:
            return False
        if self.players[iplayer].is_reached:
            return False
        if not self.check_player_is_menzen(iplayer):
            return False
        # Test tenpai separately for each proposed discard.
        return bool(self.player_scores[iplayer] >= 10)

    def compute_chi_availables(self, iplayer, from_who, tile):
        """Order by run start and then by physical tile order in the hand."""
        kind = tile // 4
        if kind >= 27:
            return []
        suit_start = kind - kind % 9
        hand = self.players[iplayer].hand
        options = []
        for start in range(max(kind - 2, suit_start), min(kind, suit_start + 6) + 1):
            choices = [
                [tile] if t == kind else [v for v in hand if v // 4 == t]
                for t in range(start, start + 3)
            ]
            for run in product(*choices):
                forbidden = chi_forbidden(kind, kind - start)
                # A call is illegal if every remaining tile is barred from discard.
                if any(t not in run and t // 4 not in forbidden for t in hand):
                    options.append((from_who, kind - start, list(run)))
        return options

    def compute_pon_availables(self, iplayer, from_who, tile):
        """Legacy order is by the fourth (omitted) tile, including red fives."""
        base = tile - tile % 4
        owned = {t for t in self.players[iplayer].hand if t // 4 == tile // 4}
        if len(owned) < 2:
            return []
        choices = []
        for omitted in range(base, base + 4):
            if omitted == tile or (len(owned) == 2 and omitted in owned):
                continue
            tiles = [t for t in range(base, base + 4) if t != omitted]
            choices.append((from_who, tiles.index(tile), tiles))
        return choices

    def compute_daiminkan_availables(self, iplayer, from_who, tile):
        base = tile - tile % 4
        if sum(t // 4 == tile // 4 for t in self.players[iplayer].hand) != 3:
            return []
        return [(from_who, tile % 4, list(range(base, base + 4)))]

    def compute_chakan_availables(self, iplayer):
        hand = [t // 4 for t in self.players[iplayer].hand]
        chakan_availables = []
        for ipon, pon in enumerate(self.players[iplayer].pons):
            if pon[0] // 4 in hand:  # available chakan
                hand_index = hand.index(pon[0] // 4)
                meld_tiles = pon + [self.players[iplayer].hand[hand_index]]
                meld_from_who = self.players[iplayer].pons_from_who[ipon]
                meld_called = self.players[iplayer].pons_called[ipon]
                chakan_availables.append((meld_from_who, meld_called, meld_tiles))
        return chakan_availables

    def compute_ankan_availables(self, iplayer):
        hand = [t // 4 for t in self.players[iplayer].hand]
        tile_type_keep_nums = np.zeros((NUM_TILE_TYPE,), dtype="int32")
        for tile_type in hand:
            tile_type_keep_nums[tile_type] += 1
        ankan_available_bases = np.where(tile_type_keep_nums == 4)[0]
        ankan_availables = []
        for base in ankan_available_bases:
            meld_tiles = [4 * base, 1 + 4 * base, 2 + 4 * base, 3 + 4 * base]
            meld_from_who = iplayer
            meld_called = -1
            ankan_availables.append((meld_from_who, meld_called, meld_tiles))
        return ankan_availables

    def compute_reach_ankan_availables(self, iplayer, new_tile):
        assert self.players[iplayer].is_reached
        hand = [t // 4 for t in self.players[iplayer].hand]
        tile_type_keep_nums = np.zeros((NUM_TILE_TYPE,), dtype="int32")
        for tile_type in hand:
            tile_type_keep_nums[tile_type] += 1
        ankan_availables = []
        if tile_type_keep_nums[new_tile // 4] < 4:
            return ankan_availables

        tile_type_keep_nums[new_tile // 4] -= 4
        for tile_type in self.players[iplayer].waiting_type:
            tile_type_keep_nums[tile_type] += 1
            if not self.check_agari_from_keep_nums(tile_type_keep_nums):
                return ankan_availables
            tile_type_keep_nums[tile_type] -= 1
        base = new_tile // 4
        meld_tiles = [4 * base, 1 + 4 * base, 2 + 4 * base, 3 + 4 * base]
        meld_from_who = iplayer
        meld_called = -1
        ankan_availables.append((meld_from_who, meld_called, meld_tiles))
        return ankan_availables

    def check_player_is_menzen(self, iplayer):
        return (
            len(self.players[iplayer].chis) == 0
            and len(self.players[iplayer].pons) == 0
            and len(self.players[iplayer].daiminkans) == 0
            and len(self.players[iplayer].chakans) == 0
        )

    def check_player_is_not_called(self, iplayer):
        return (
            len(self.players[iplayer].chis) == 0
            and len(self.players[iplayer].pons) == 0
            and len(self.players[iplayer].daiminkans) == 0
            and len(self.players[iplayer].chakans) == 0
            and len(self.players[iplayer].ankans) == 0
        )

    def check_player_is_tenpai(self, iplayer):
        return len(self.players[iplayer].waiting_type) > 0

    def check_player_is_furiten(self, iplayer):
        if len(self.players[iplayer].waiting_type) == 0:
            return False
        for tile in self.players[iplayer].thrown:
            if tile // 4 in self.players[iplayer].waiting_type:
                return True
        return False

    def remove_meld_tiles_from_player_hand(
        self, iplayer, meld_type, meld_from_who, meld_called, meld_tiles
    ):
        assert meld_type in ["chi", "pon", "daiminkan", "chakan", "ankan"]
        if meld_type != "chakan":
            for itile, tile in enumerate(meld_tiles):
                if itile != meld_called:
                    assert tile in self.players[iplayer].hand
                    tile_index = self.players[iplayer].hand.index(tile)
                    del self.players[iplayer].hand[tile_index]
        else:
            assert meld_tiles[-1] in self.players[iplayer].hand
            tile_index = self.players[iplayer].hand.index(meld_tiles[-1])
            del self.players[iplayer].hand[tile_index]

    def add_meld_tiles_to_player(
        self, iplayer, meld_type, meld_from_who, meld_called, meld_tiles
    ):
        assert meld_type in ["chi", "pon", "daiminkan", "chakan", "ankan"]
        if meld_type == "chakan":  # remove pon
            chakan_index = -1
            for ipon, pon in enumerate(self.players[iplayer].pons):
                if pon == meld_tiles[:-1]:
                    chakan_index = ipon
                    break
            assert chakan_index >= 0
            assert meld_from_who == self.players[iplayer].pons_from_who[chakan_index]
            assert meld_called == self.players[iplayer].pons_called[chakan_index]
            del self.players[iplayer].pons[chakan_index]
            del self.players[iplayer].pons_from_who[chakan_index]
            del self.players[iplayer].pons_called[chakan_index]
        getattr(self.players[iplayer], meld_type + "s").append(meld_tiles)
        if meld_type != "ankan":
            getattr(self.players[iplayer], meld_type + "s_from_who").append(
                meld_from_who
            )
            getattr(self.players[iplayer], meld_type + "s_called").append(meld_called)
        else:
            assert meld_from_who == iplayer
            assert meld_called == -1
        # cumulative infos
        self.players[iplayer].cumulative_melds.append(meld_tiles)
        self.players[iplayer].cumulative_melds_from_who.append(meld_from_who)
        self.players[iplayer].cumulative_melds_called.append(meld_called)
        self.players[iplayer].cumulative_melds_type.append(meld_type)
