"""Match state and event transitions. Adapted from japanese-mahjong-ai (268cf7a)."""

from collections import defaultdict

import numpy as np

from .calls import Calls, chi_forbidden
from .constants import (
    AKADORAS,
    NUM_STARTING_HAND_TILE,
    NUM_TILE,
    NUM_TILE_TYPE,
    NUM_USABLE_TILE,
)
from .features import Features
from .hands import ORPHANS, is_win, waits
from .rules import rules_for
from .scoring import Scoring


class MahjongPlayerData:
    def __init__(self):
        self.initialize_variables()

    def initialize_variables(self):
        self.hand = []  ## should not be used for unknown

        self.cumulative_melds = []
        self.cumulative_melds_from_who = []
        self.cumulative_melds_called = []
        self.cumulative_melds_type = []

        self.chis = []
        self.chis_from_who = []
        self.chis_called = []

        self.pons = []
        self.pons_from_who = []
        self.pons_called = []

        self.daiminkans = []
        self.daiminkans_from_who = []
        self.daiminkans_called = []

        self.chakans = []
        self.chakans_from_who = []
        self.chakans_called = []

        self.ankans = []

        self.thrown = []
        self.thrown_is_called = []
        self.thrown_is_reached = []
        self.waiting_type = []  ## should not be used for unknown
        self.waiting_score = []  ## should not be used for unknown
        self.waiting_limit = []  ## should not be used for unknown

        self.agari_infos = []

        self.is_first = True
        self.is_reached = False
        self.is_double_reached = False
        self.is_ippatsu = False
        self.is_furiten = False  ## should not be used for unknown
        self.is_temp_furiten = False  ## should not be used for unknown
        self.is_called_by_other = False
        self.is_connected = True

        self.pao_who = -1

        # Other infos
        self.hand_infos = []  ## should not be used for unknown
        self.thrown_infos = []
        self.is_tsumo_giri = False
        self.is_reach_available = False
        self.last_tsumoed = False
        self.last_minkanned = False
        self.last_rinshan = False
        self.is_ready_to_reach = False
        self.last_chi = -1
        self.last_pon = -1
        self.opponent = -1
        self.safe_tile_types = []
        self.tiles_cannot_be_thrown = []
        self.last_tsumo_giri = False

        self.is_agari = False
        self.is_agari_by_who = False
        self.agari_score = 0

    def blind_variables(self):
        self.hand = None
        self.waiting_type = None
        self.waiting_score = None
        self.waiting_limit = None
        self.is_furiten = None
        self.is_temp_furiten = None
        self.hand_infos = None
        self.is_reach_available = None
        self.tiles_cannot_be_thrown = None


class MahjongBoard(Calls, Features, Scoring):
    def __init__(
        self, game_type=169, play_mode="self_play", *, rng=None, rules="tenhou"
    ):
        self.rules = rules_for(rules)
        self.rng = rng if rng is not None else np.random.RandomState()
        self.initialize_game_variables(game_type, play_mode)
        self.initialize_round_variables()

    def initialize_game_variables(self, game_type, play_mode):
        # 1. Fixed information for whole game.

        self.game_type = game_type
        assert play_mode in [
            "self_play",
            "blind_play",
            "virtual_play",
            "log_play",
            "log_self_play",
            "log_debug_play",
        ]
        self.play_mode = play_mode
        self.start_score = 250
        self.target_score = 300
        """
        Game type decoding:
        0 - 1 - online, 0 - bots
        1 - aka forbiden
        2 - kuitan forbidden
        3 - hanchan
        4 - 3man
        5 - dan flag
        6 - fast game
        7 - dan flag
        Game type:   9, 00001001, game number :      2, type strings : 四鳳南喰赤－
        Game type: 161, 10100001, game number :   1393, type strings : 四鳳東喰赤  四鳳東喰赤－
        Game type: 163, 10100011, game number :     20, type strings : 四鳳東喰－  四鳳東喰－－
        Game type: 167, 10100111, game number :    204, type strings : 四鳳東－－  四鳳東－－－
        Game type: 169, 10101001, game number : 720170, type strings : 四鳳南喰赤  四鳳南喰赤－
        Game type: 171, 10101011, game number :   1994, type strings : 四鳳南喰－  四鳳南喰－－
        Game type: 175, 10101111, game number :     21, type strings : 四鳳南－－  四鳳南－－－
        Game type: 177, 10110001, game number :   3523, type strings : 三鳳東喰赤  三鳳東喰赤－
        Game type: 185, 10111001, game number : 322061, type strings : 三鳳南喰赤  三鳳南喰赤－
        Game type: 225, 11100001, game number : 403019, type strings : 四鳳東喰赤  四鳳東喰赤－
        Game type: 233, 11101001, game number :   1676, type strings : 四鳳南喰赤  四鳳南喰赤－
        Game type: 241, 11110001, game number :    340, type strings : 三鳳東喰赤  三鳳東喰赤－
        Game type: 249, 11111001, game number :    797, type strings : 三鳳南喰赤  三鳳南喰赤－
        """
        self.use_akadora = (game_type // 2) % 2 == 0
        if self.use_akadora:
            self.akadoras = AKADORAS[:]
        else:
            self.akadoras = []
        self.allow_kuitan = (game_type // 4) % 2 == 0
        if (game_type // 16) % 2 == 1:
            self.num_player = 3
        else:
            self.num_player = 4
        if (game_type // 8) % 2 == 1:
            self.num_round = 2 * self.num_player
        else:
            self.num_round = self.num_player
        self.max_num_round = self.num_round + self.num_player
        self.uma = self.rules.uma
        self.oka = self.num_player * (self.rules.return_score - self.start_score)

        assert self.num_player == 4

        self.my_player = -1  # used for blind play

    def initialize_round_variables(self):

        # 2. Fixed information for each game.
        self.owari_points = None
        self.player_names = np.array(["", "", "", ""])
        self.player_scores = np.ones((self.num_player,), dtype="int") * self.start_score
        self.oya = 0
        self.current_round = 0
        self.combo = 0
        self.reach_stick = 0

        # 3. Main information for each game.
        self.remain_tile_num = NUM_USABLE_TILE
        self.dora_indicators = []
        self.doras = []
        self.uradora_indicators = []
        self.uradoras = []

        # 4. Main player data
        self.players = [MahjongPlayerData() for _ in range(self.num_player)]

        # 5. Other Informations
        self.num_kan = 0
        self.remain_tile_type_nums = [4] * NUM_TILE_TYPE
        self.agari_tile = -1

        #    self.blind_board(2)

    def blind_board(self, my_player, play_mode="blind_play"):
        assert play_mode in ["blind_play", "virtual_play"]
        self.play_mode = play_mode
        self.my_player = my_player
        for j in range(self.num_player - 1):
            jplayer = (self.my_player + 1 + j) % (self.num_player)
            self.players[jplayer].blind_variables()

    # These processes may have next processes
    # next process is form of (type, who, details)

    def process_init(self, event_init):  # Start process
        (
            _,
            is_reinit,
            dora_indicators,
            hands,
            throwns,
            melds,
            oya,
            round,
            combo,
            reach_stick,
            total_scores,
        ) = event_init
        assert self.play_mode != "virtual_play"  # For virtual play no init signal

        if is_reinit:
            assert self.play_mode == "blind_play"

        if self.play_mode in ["blind_play", "log_play", "log_self_play"]:
            self.player_scores = np.array(total_scores).astype("int")
            self.oya = oya
            self.current_round = round
            self.combo = combo
            self.reach_stick = reach_stick

        if self.play_mode != "blind_play":
            assert self.oya == self.current_round % self.num_player

        self.remain_tile_num = NUM_USABLE_TILE
        self.dora_indicators = dora_indicators[:]
        if not is_reinit:
            assert len(self.dora_indicators) == 1
        self.doras = [
            self.compute_dora_tile_type(dora_indicator)
            for dora_indicator in self.dora_indicators
        ]
        self.uradora_indicators = []
        self.uradoras = []
        assert len(hands) == self.num_player
        for jplayer, hand in enumerate(hands):
            self.players[jplayer].initialize_variables()
            if self.play_mode != "blind_play" or jplayer == self.my_player:
                self.players[jplayer].hand = hand[:]
                self.players[jplayer].hand = sorted(self.players[jplayer].hand)
                self.acquire_waiting_tile_types(jplayer)
                if not is_reinit:
                    assert len(hand) == NUM_STARTING_HAND_TILE
            else:
                self.players[jplayer].blind_variables()
            self.remain_tile_num -= NUM_STARTING_HAND_TILE

        if is_reinit:
            for iplayer, meld in enumerate(melds):
                for meld_type, meld_from_who, meld_called, meld_tiles in meld:
                    # 1. add meld
                    getattr(self.players[iplayer], meld_type + "s").append(meld_tiles)
                    if meld_type != "ankan":
                        getattr(self.players[iplayer], meld_type + "s_from_who").append(
                            meld_from_who
                        )
                        getattr(self.players[iplayer], meld_type + "s_called").append(
                            meld_called
                        )
                    else:
                        assert meld_from_who == iplayer
                        assert meld_called == -1
                    # cumulative infos
                    if (
                        meld_type == "chakan"
                    ):  # add previous pon to cumulative melds to avoid confusion.
                        self.players[iplayer].cumulative_melds.append(meld_tiles[:-1])
                        self.players[iplayer].cumulative_melds_from_who.append(
                            meld_from_who
                        )
                        self.players[iplayer].cumulative_melds_called.append(
                            meld_called
                        )
                        self.players[iplayer].cumulative_melds_type.append("pon")
                    self.players[iplayer].cumulative_melds.append(meld_tiles)
                    self.players[iplayer].cumulative_melds_from_who.append(
                        meld_from_who
                    )
                    self.players[iplayer].cumulative_melds_called.append(meld_called)
                    self.players[iplayer].cumulative_melds_type.append(meld_type)
                    # 2. add thrown
                    if meld_type != "ankan":
                        assert iplayer != meld_from_who
                        self.players[meld_from_who].thrown.append(
                            meld_tiles[meld_called]
                        )
                        self.players[meld_from_who].thrown_is_called.append(True)
                        self.players[meld_from_who].thrown_is_reached.append(False)
                    # 3. move remain_tile_num
                    if meld_type in ["chi", "pon"]:
                        self.remain_tile_num += 1
                    elif meld_type == "ankan":
                        self.remain_tile_num -= 1
            for iplayer, thrown in enumerate(throwns):
                is_reached_flag = False
                for thrown_tile in thrown:
                    # 1. add thrown
                    if thrown_tile == 255:
                        is_reached_flag = True
                    else:
                        assert 0 <= thrown_tile < NUM_TILE
                        self.players[iplayer].thrown.append(thrown_tile)
                        self.players[iplayer].thrown_is_called.append(False)
                        self.players[iplayer].thrown_is_reached.append(is_reached_flag)
                        is_reached_flag = False
                    # 2. move remain_tile_num
                    self.remain_tile_num -= 1
                if is_reached_flag:
                    self.players[iplayer].thrown_is_reached[-1] = True
            for iplayer in range(self.num_player):
                if self.play_mode != "blind_play" or iplayer == self.my_player:
                    self.players[iplayer].is_furiten = self.check_player_is_furiten(
                        iplayer
                    )

        self.num_kan = 0
        if is_reinit:  # recompute number of kans
            for jplayer in range(self.num_player):
                player_num_kan = (
                    len(self.players[jplayer].daiminkans)
                    + len(self.players[jplayer].chakans)
                    + len(self.players[jplayer].ankans)
                )
                self.num_kan += player_num_kan

        self.remain_tile_type_nums = [4] * NUM_TILE_TYPE
        for dora_indicator in self.dora_indicators:
            self.remain_tile_type_nums[dora_indicator // 4] -= 1
            assert self.remain_tile_type_nums[dora_indicator // 4] >= 0
        if is_reinit:  # compute remain_tile_type_nums for throwns and melds
            for jplayer in range(self.num_player):
                for tile in self.players[jplayer].thrown:
                    self.remain_tile_type_nums[tile // 4] -= 1
                    assert self.remain_tile_type_nums[tile // 4] >= 0
            for jplayer in range(self.num_player):
                for meld_called, meld_tiles in zip(
                    self.players[jplayer].chis_called, self.players[jplayer].chis
                ):
                    for it in range(3):
                        if meld_called != it:
                            self.remain_tile_type_nums[meld_tiles[it] // 4] -= 1
                            assert self.remain_tile_type_nums[meld_tiles[it] // 4] >= 0
                for meld_tiles in self.players[jplayer].pons:
                    self.remain_tile_type_nums[meld_tiles[0] // 4] -= 2
                    assert self.remain_tile_type_nums[meld_tiles[0] // 4] >= 0
                for meld_tiles in self.players[jplayer].daiminkans:
                    self.remain_tile_type_nums[meld_tiles[0] // 4] -= 3
                    assert self.remain_tile_type_nums[meld_tiles[0] // 4] == 0
                for meld_tiles in self.players[jplayer].chakans:
                    self.remain_tile_type_nums[meld_tiles[0] // 4] -= 3
                    assert self.remain_tile_type_nums[meld_tiles[0] // 4] == 0
                for meld_tiles in self.players[jplayer].ankans:
                    self.remain_tile_type_nums[meld_tiles[0] // 4] -= 4
                    assert self.remain_tile_type_nums[meld_tiles[0] // 4] == 0

        self.agari_tile = -1

        if self.play_mode == "log_play":
            for iplayer in range(self.num_player):
                jplayer = (
                    iplayer + 1 + int((self.num_player - 1) * self.rng.random_sample())
                ) % self.num_player
                assert iplayer != jplayer
                self.players[iplayer].opponent = jplayer

        if self.play_mode in ["self_play", "blind_play", "log_play", "log_self_play"]:
            for iplayer in range(self.num_player):
                jplayer = self.players[iplayer].opponent
                self.add_thrown_info_to_player(iplayer, jplayer, -1)
            if is_reinit:
                meld_flag = False
                for iplayer, meld in enumerate(melds):
                    for meld_type, meld_from_who, meld_called, meld_tiles in meld:
                        meld_flag = True
                        if meld_type != "ankan":
                            assert iplayer != meld_from_who
                            self.add_thrown_info_to_player(
                                meld_from_who, -1, meld_tiles[meld_called]
                            )
                            self.players[meld_from_who].is_first = False
                        if meld_type in ["chi", "pon", "daiminkan"]:
                            self.players[meld_from_who].is_called_by_other = True
                if meld_flag:
                    for iplayer in range(self.num_player):
                        self.players[iplayer].is_first = False
                for iplayer, thrown in enumerate(throwns):
                    for ithrown, thrown_tile in enumerate(thrown):
                        if thrown_tile == 255:
                            self.players[iplayer].is_ready_to_reach = True
                            self.players[iplayer].is_reached = True
                            # No ippatsu, since may be called by other
                            if ithrown == 0:
                                self.players[iplayer].is_double_reached = True
                        else:
                            if (
                                self.players[iplayer].is_reached
                                and not self.players[iplayer].is_ready_to_reach
                            ):
                                self.players[iplayer].is_tsumo_giri = True
                            self.add_thrown_info_to_player(iplayer, -1, thrown_tile)
                            self.players[iplayer].is_first = False
                            self.players[iplayer].is_ready_to_reach = False
                            self.players[iplayer].is_tsumo_giri = False
                    self.players[iplayer].is_ready_to_reach = False

        next_processes = []
        if self.play_mode in [
            "self_play",
            "blind_play",
            "log_self_play",
            "log_debug_play",
        ]:
            if not is_reinit:
                # next event : tuvw
                iplayer = self.oya
                next_processes.append(("tuvw", iplayer))
            else:
                next_processes.append(("tuvw", -1))  # Who is next turn?

        return next_processes

    def process_owari(self):  # Last process
        oya_init = (self.oya - self.current_round) % self.num_player
        eps = 1e-8
        owari_points = np.copy(self.player_scores).astype("float")
        owari_points = np.concatenate(
            [owari_points[oya_init:], owari_points[:oya_init]]
        )
        owari_points -= self.rules.return_score
        argsort = np.argsort(
            -owari_points + eps * np.arange(len(owari_points))
        )  # argsort[0] is top
        owari_points[argsort[0]] += 10 * self.reach_stick
        owari_points[argsort[0]] += self.oka
        owari_points /= 10.0
        for i, v in enumerate(self.uma):
            owari_points[argsort[i]] += v
            owari_points[argsort[-1 - i]] -= v
        owari_points = np.concatenate(
            [
                owari_points[self.num_player - oya_init :],
                owari_points[: self.num_player - oya_init],
            ]
        )
        self.owari_points = owari_points

    def process_n(self, event_n, *, meld=None):
        _, meld_type, iplayer, (meld_from_who, meld_called, meld_tiles) = event_n

        if self.play_mode == "log_play":  # data acquire
            # 1. add late hand info
            self._players_late_hand_infos_to_add = defaultdict(dict)
            meld_done = (meld_from_who, meld_called, meld_tiles)
            assert (
                iplayer in self._players_hand_infos_to_add
                and meld_type in self._players_hand_infos_to_add[iplayer]
            )
            self._players_late_hand_infos_to_add[iplayer][meld_type + "_done"] = (
                meld_done
            )
            if meld_type == "chi":
                self._players_late_hand_infos_to_add[meld_from_who]["chi_ed"] = (
                    meld_tiles[meld_called],
                    meld_called,
                )
            elif meld_type == "pon":
                self._players_late_hand_infos_to_add[meld_from_who]["pon_ed"] = (
                    meld_tiles[meld_called],
                    iplayer,
                )
            if meld_type == "pon" or meld_type == "daiminkan":
                jplayer = (meld_from_who + 1) % self.num_player
                if (
                    jplayer != iplayer
                    and jplayer in self._players_hand_infos_to_add
                    and "chi" in self._players_hand_infos_to_add[jplayer]
                ):  # remove chi from player
                    self._players_late_hand_infos_to_add[jplayer]["chi_remove"] = (
                        meld_done
                    )
            for jplayer in self._players_late_hand_infos_to_add:
                self.add_late_hand_info_to_player(
                    jplayer, self._players_late_hand_infos_to_add[jplayer]
                )

            # 2. add hand info
            self._players_hand_infos_to_add = defaultdict(dict)
            if meld_type == "chakan":
                for j in range(self.num_player - 1):
                    jplayer = (iplayer + 1 + j) % self.num_player
                    if (
                        not self.players[jplayer].is_furiten
                        and not self.players[jplayer].is_temp_furiten
                    ):
                        agari_availables = self.compute_agari_availables(
                            jplayer, iplayer, meld_tiles[-1], "chakan"
                        )
                        if len(agari_availables) > 0:  # agari acquire
                            self._players_hand_infos_to_add[jplayer]["ron"] = (
                                meld_tiles[-1]
                            )
            for jplayer in self._players_hand_infos_to_add:
                self.add_hand_info_to_player(
                    jplayer, hand_infos_to_add=self._players_hand_infos_to_add[jplayer]
                )

        #    if self.play_mode not in ['blind_play', 'virtual_play'] or iplayer == self.my_player:
        #    assert(int(self.players[iplayer].last_chi >= 0) + int(self.players[iplayer].last_pon >= 0) +
        #        int(self.players[iplayer].last_tsumoed) == 1)
        #    else:
        #        assert (int(self.players[iplayer].last_chi >= 0) + int(self.players[iplayer].last_pon >= 0) +
        #            int(self.players[iplayer].last_tsumoed) == 0) # should tsumo
        #        self.remain_tile_num -= 1

        if (
            self.play_mode not in ["blind_play", "virtual_play"]
            or iplayer == self.my_player
        ):
            if meld is None or meld.check:
                self.remove_meld_tiles_from_player_hand(
                    iplayer, meld_type, meld_from_who, meld_called, meld_tiles
                )
            if meld is not None:
                if meld.event != event_n or (
                    meld.check and self.players[iplayer].hand != meld.hand
                ):
                    raise ValueError("stale or incorrect WU meld")
                self.players[iplayer].hand = meld.hand
        self.add_meld_tiles_to_player(
            iplayer, meld_type, meld_from_who, meld_called, meld_tiles
        )
        # check pao
        if self.check_pao(iplayer, meld_type, meld_from_who, meld_tiles):
            self.players[iplayer].pao_who = meld_from_who
        self.agari_tile = meld_tiles[-1]
        if meld is not None and meld_type in ("chi", "pon"):
            self.players[iplayer].tiles_cannot_be_thrown = meld.forbidden
        elif meld_type == "pon":
            base = meld_tiles[0] // 4
            self.players[iplayer].tiles_cannot_be_thrown = [
                base * 4 + t for t in range(4)
            ]
        elif meld_type == "chi":
            base = meld_tiles[meld_called] // 4
            self.players[iplayer].tiles_cannot_be_thrown = [
                kind * 4 + t
                for kind in chi_forbidden(base, meld_called)
                for t in range(4)
            ]

        next_processes = []
        if self.play_mode in [
            "self_play",
            "blind_play",
            "virtual_play",
            "log_self_play",
            "log_debug_play",
        ]:
            # next event of chi : defg
            # next event of pon : defg
            # next event of daiminkan : tuvw
            # next event of ankan : (dora)-dora-tuvw
            # next event of chakan : (dora)-tuvw, (dora)-agari
            if meld_type == "chi" or meld_type == "pon":
                assert not self.players[iplayer].last_minkanned
                next_processes.append(
                    ("defg", iplayer, self.players[iplayer].tiles_cannot_be_thrown)
                )
            elif meld_type == "daiminkan":
                assert not self.players[iplayer].last_minkanned
                next_processes.append(("tuvw", iplayer))
            elif meld_type == "ankan":
                if self.rules.rob_concealed_orphans and meld_tiles[-1] // 4 in ORPHANS:
                    # Only a closed thirteen-orphans hand can rob an ankan.
                    # Offer it before the new indicator or replacement draw.
                    for offset in (1, 2, 3):
                        seat = (iplayer + offset) % 4
                        opponent = self.players[seat]
                        if (
                            opponent.hand is None
                            or len(opponent.hand) != 13
                            or opponent.is_furiten
                            or opponent.is_temp_furiten
                            or any(t // 4 not in ORPHANS for t in opponent.hand)
                        ):
                            continue
                        wins = self.compute_agari_availables(
                            seat, iplayer, meld_tiles[-1], "chakan"
                        )
                        if wins and 47 in wins[0][4]:
                            next_processes.append(("agari", seat, wins[0]))
                            if opponent.is_reached:
                                opponent.is_furiten = True
                            else:
                                opponent.is_temp_furiten = True
                if self.players[iplayer].last_minkanned:  # dora of last minkan
                    next_processes.append(("dora",))
                next_processes.append(("dora",))
                next_processes.append(("tuvw", iplayer))
            else:
                assert meld_type == "chakan"
                for j in range(self.num_player - 1):
                    jplayer = (iplayer + 1 + j) % self.num_player
                    if (
                        self.play_mode not in ["blind_play", "virtual_play"]
                        or jplayer == self.my_player
                    ):
                        if (
                            not self.players[jplayer].is_furiten
                            and not self.players[jplayer].is_temp_furiten
                        ):
                            agari_availables = self.compute_agari_availables(
                                jplayer, iplayer, meld_tiles[-1], "chakan"
                            )
                            if len(agari_availables) > 0:
                                next_processes.append(
                                    ("agari", jplayer, agari_availables[0])
                                )
                    elif self.play_mode == "virtual_play" and jplayer != self.my_player:
                        next_processes.append(("agari", jplayer, (iplayer, "chakan")))
                if self.players[iplayer].last_minkanned:  # dora of last minkan
                    next_processes.append(("dora",))
                next_processes.append(("tuvw", iplayer))

        # set conditions
        self.players[iplayer].last_tsumoed = False
        if meld_type in ["chi", "pon"]:
            self.players[iplayer].is_reach_available = False
        if meld_type in ["daiminkan", "chakan", "ankan"]:
            self.num_kan += 1
            self.players[iplayer].last_rinshan = True
            # recompute waiting tile types
            if (
                self.play_mode not in ["blind_play", "virtual_play"]
                or iplayer == self.my_player
            ) and not self.players[iplayer].is_reached:
                if meld is None or meld.check:
                    self.acquire_waiting_tile_types(iplayer)
                    self.players[iplayer].is_furiten = self.check_player_is_furiten(
                        iplayer
                    )
                    if meld is not None and (
                        self.players[iplayer].waiting_type != meld.waiting
                        or self.players[iplayer].is_furiten != meld.furiten
                    ):
                        raise ValueError("WU kan wait mismatch")
                else:
                    self.players[iplayer].waiting_type = meld.waiting
                    self._waiting_prices(iplayer)
                    self.players[iplayer].is_furiten = meld.furiten
        if meld_type in ["daiminkan", "chakan"]:
            self.players[iplayer].last_minkanned = True
        else:
            self.players[iplayer].last_minkanned = False
        if meld_type in ["chi", "pon", "daiminkan"]:
            assert self.players[meld_from_who].thrown[-1] == meld_tiles[meld_called]
            self.players[meld_from_who].thrown_is_called[-1] = True
            self.players[meld_from_who].is_called_by_other = True
        for jplayer in range(self.num_player):
            self.players[jplayer].is_first = False
            self.players[jplayer].is_ippatsu = False
        if meld_type == "chi":
            self.players[iplayer].last_chi = meld_tiles[0] // 4
        elif meld_type == "pon":
            self.players[iplayer].last_pon = meld_tiles[0] // 4

        if not self.players[iplayer].is_reached:  # player is reached
            del self.players[iplayer].safe_tile_types[:]
        if meld_type == "chakan":
            for j in range(self.num_player - 1):
                jplayer = (iplayer + 1 + j) % self.num_player
                self.players[jplayer].safe_tile_types.append(meld_tiles[-1] // 4)
                if (
                    self.play_mode not in ["blind_play", "virtual_play"]
                    or jplayer == self.my_player
                ) and (
                    meld_tiles[-1] // 4 in self.players[jplayer].waiting_type
                ):  # temp furiten
                    if self.players[jplayer].is_reached:
                        self.players[jplayer].is_furiten = True
                    else:
                        self.players[jplayer].is_temp_furiten = True

        if meld_type == "chi":
            for it in range(3):
                if meld_called != it:
                    self.remain_tile_type_nums[meld_tiles[it] // 4] -= 1
                    assert self.remain_tile_type_nums[meld_tiles[it] // 4] >= 0
        elif meld_type == "pon":
            self.remain_tile_type_nums[meld_tiles[0] // 4] -= 2
            assert self.remain_tile_type_nums[meld_tiles[0] // 4] >= 0
        elif meld_type == "daiminkan":
            self.remain_tile_type_nums[meld_tiles[0] // 4] -= 3
            assert self.remain_tile_type_nums[meld_tiles[0] // 4] == 0
        elif meld_type == "chakan":
            self.remain_tile_type_nums[meld_tiles[0] // 4] -= 1
            assert self.remain_tile_type_nums[meld_tiles[0] // 4] == 0
        elif meld_type == "ankan":
            self.remain_tile_type_nums[meld_tiles[0] // 4] -= 4
            assert self.remain_tile_type_nums[meld_tiles[0] // 4] == 0

        return next_processes

    def process_tuvw(self, event_tuvw, *, draw=None):
        _, iplayer, new_tile = event_tuvw

        if (
            self.play_mode == "virtual_play"
            and new_tile in self.players[self.my_player].hand
        ):  # multiple tile problem.
            base = new_tile // 4
            if base * 4 + 1 not in self.players[self.my_player].hand:
                new_tile = base * 4 + 1
            elif base * 4 + 2 not in self.players[self.my_player].hand:
                new_tile = base * 4 + 2
            elif base * 4 + 3 not in self.players[self.my_player].hand:
                new_tile = base * 4 + 3
            else:
                assert base * 4 not in self.players[self.my_player].hand
                new_tile = base * 4

        if (
            self.play_mode not in ["blind_play", "virtual_play"]
            or iplayer == self.my_player
        ):
            self.add_tile_to_player(iplayer, new_tile)
        self.remain_tile_num -= 1
        self.agari_tile = new_tile
        self.players[iplayer].tiles_cannot_be_thrown = []
        if draw is not None:
            ankan_availables, chakan_availables = draw.offers(self, iplayer, new_tile)
        self.players[iplayer].is_reach_available = (
            draw.reach if draw is not None else self.check_reach_available(iplayer)
        )

        if self.play_mode == "log_play":  # data acquire
            # 1. add late hand info
            if not self.players[iplayer].last_rinshan and not (
                self.players[iplayer].is_first and iplayer == self.oya
            ):
                self.add_late_hand_info_to_player(
                    (iplayer - 1) % self.num_player, {"next_tile": new_tile}
                )
            # 2. add hand info
            self._players_hand_infos_to_add = defaultdict(dict)
            agari_type = (
                "tsumo" if not self.players[iplayer].last_rinshan else "rinshan_tsumo"
            )
            agari_availables = self.compute_agari_availables(
                iplayer, iplayer, new_tile, agari_type
            )
            if len(agari_availables) > 0:  # agari acquire
                self._players_hand_infos_to_add[iplayer]["tsumo"] = True
            if self.check_yao9(iplayer):  # yao9 acquire
                self._yao9_player = iplayer
                self._players_hand_infos_to_add[iplayer]["yao9"] = True
            if self.remain_tile_num > 0 and self.num_kan < 4:
                if self.players[iplayer].is_reached:
                    ankan_availables = self.compute_reach_ankan_availables(
                        iplayer, new_tile
                    )
                    if len(ankan_availables) > 0:  # ankan acquire
                        self._players_hand_infos_to_add[iplayer]["ankan"] = (
                            ankan_availables
                        )
                if not self.players[iplayer].is_reached:
                    ankan_availables = self.compute_ankan_availables(iplayer)
                    if len(ankan_availables) > 0:  # ankan acquire
                        self._players_hand_infos_to_add[iplayer]["ankan"] = (
                            ankan_availables
                        )
                    chakan_availables = self.compute_chakan_availables(iplayer)
                    if len(chakan_availables) > 0:  # chakan acquire
                        self._players_hand_infos_to_add[iplayer]["chakan"] = (
                            chakan_availables
                        )
            for jplayer in self._players_hand_infos_to_add:
                self.add_hand_info_to_player(
                    jplayer, hand_infos_to_add=self._players_hand_infos_to_add[jplayer]
                )

        next_processes = []
        if self.play_mode in [
            "self_play",
            "blind_play",
            "virtual_play",
            "log_self_play",
            "log_debug_play",
        ]:
            # next event of tuvw : (dora)-defg, (reach1)-defg, n, agari, ryuukyoku
            # agari
            if (
                self.play_mode not in ["blind_play", "virtual_play"]
                or iplayer == self.my_player
            ):
                agari_type = (
                    "tsumo"
                    if not self.players[iplayer].last_rinshan
                    else "rinshan_tsumo"
                )
                agari_availables = (
                    self.compute_agari_availables(
                        iplayer, iplayer, new_tile, agari_type
                    )
                    if draw is None or draw.tsumo
                    else []
                )
                if len(agari_availables) > 0:
                    next_processes.append(("agari", iplayer, agari_availables[0]))
                # yao9
                if self.check_yao9(iplayer) if draw is None else draw.nine:
                    next_processes.append(("ryuukyoku", "yao9", iplayer))
                # n
                if self.remain_tile_num > 0 and self.num_kan < 4:
                    if draw is None:
                        reached = self.players[iplayer].is_reached
                        ankan_availables = (
                            self.compute_reach_ankan_availables(iplayer, new_tile)
                            if reached
                            else self.compute_ankan_availables(iplayer)
                        )
                        chakan_availables = (
                            [] if reached else self.compute_chakan_availables(iplayer)
                        )
                    if ankan_availables:
                        next_processes.append(("n", "ankan", iplayer, ankan_availables))
                    if chakan_availables:
                        next_processes.append(
                            ("n", "chakan", iplayer, chakan_availables)
                        )
            elif self.play_mode == "virtual_play" and iplayer != self.my_player:
                assert not self.players[iplayer].last_rinshan
                next_processes.append(("agari", iplayer, (iplayer, "tsumo")))
            # dora
            if self.players[iplayer].last_minkanned:
                next_processes.append(("dora",))
            # reach1
            if self.players[iplayer].is_reach_available:
                next_processes.append(("reach", iplayer, 1))
            # defg
            next_processes.append(
                ("defg", iplayer, self.players[iplayer].tiles_cannot_be_thrown)
            )

        # set conditions
        self.players[iplayer].last_tsumoed = True

        return next_processes

    def process_defg(self, event_defg, *, transition=None):
        _, iplayer, thrown_tile, is_tsumo_giri = event_defg
        #    int(self.players[iplayer].last_tsumoed) == 1)
        #    assert(int(self.players[iplayer].last_tsumoed) == 0)
        #    if (int(self.players[iplayer].last_chi >= 0) + int(self.players[iplayer].last_pon >= 0) +
        #        int(self.players[iplayer].last_tsumoed) == 0): # should tsumo
        #        self.remain_tile_num -= 1

        if (
            self.play_mode == "virtual_play"
            and iplayer != self.my_player
            and thrown_tile in self.players[self.my_player].hand
        ):  # multiple tile problem.
            base = thrown_tile // 4
            if base * 4 + 1 not in self.players[self.my_player].hand:
                thrown_tile = base * 4 + 1
            elif base * 4 + 2 not in self.players[self.my_player].hand:
                thrown_tile = base * 4 + 2
            elif base * 4 + 3 not in self.players[self.my_player].hand:
                thrown_tile = base * 4 + 3
            else:
                assert base * 4 not in self.players[self.my_player].hand
                thrown_tile = base * 4

        if (
            self.play_mode not in ["blind_play", "virtual_play"]
            or iplayer == self.my_player
        ):
            self.players[iplayer].is_tsumo_giri = False
            if (
                self.players[iplayer].last_tsumoed
                and thrown_tile == self.players[iplayer].hand[-1]
            ):
                self.players[iplayer].is_tsumo_giri = True
        else:
            assert is_tsumo_giri is not None
            self.players[iplayer].is_tsumo_giri = is_tsumo_giri

        if transition is not None and (
            transition.board is not self
            or transition.seat != iplayer
            or transition.tile != thrown_tile
            or self.play_mode != "self_play"
            or transition.drawn != self.players[iplayer].is_tsumo_giri
        ):
            raise ValueError("stale WU discard transition")
        self.throw_tile_from_player(iplayer, thrown_tile, transition=transition)

        self.agari_tile = thrown_tile

        if self.play_mode == "log_play":  # data acquire
            # 1. add late hand info
            # 2. add hand info
            self._players_hand_infos_to_add = defaultdict(dict)
            for j in range(self.num_player - 1):
                jplayer = (iplayer + 1 + j) % self.num_player
                if (
                    not self.players[jplayer].is_furiten
                    and not self.players[jplayer].is_temp_furiten
                ):
                    agari_availables = self.compute_agari_availables(
                        jplayer, iplayer, thrown_tile, "ron"
                    )
                    if len(agari_availables) > 0:  # agari acquire
                        self._players_hand_infos_to_add[jplayer]["ron"] = thrown_tile
            if self.remain_tile_num > 0:
                for j in range(self.num_player - 1):
                    jplayer = (iplayer + 1 + j) % self.num_player
                    if not self.players[jplayer].is_reached:
                        pon_availables = self.compute_pon_availables(
                            jplayer, iplayer, thrown_tile
                        )
                        if len(pon_availables) > 0:  # pon acquire
                            self._players_hand_infos_to_add[jplayer]["pon"] = (
                                pon_availables
                            )
                            if self.num_kan < 4:
                                daiminkan_availables = (
                                    self.compute_daiminkan_availables(
                                        jplayer, iplayer, thrown_tile
                                    )
                                )
                                if len(daiminkan_availables) > 0:  # daiminkan acquire
                                    self._players_hand_infos_to_add[jplayer][
                                        "daiminkan"
                                    ] = daiminkan_availables
                jplayer = (iplayer + 1) % self.num_player
                if not self.players[jplayer].is_reached:
                    chi_availables = self.compute_chi_availables(
                        jplayer, iplayer, thrown_tile
                    )
                    if len(chi_availables) > 0:  # chi acquire
                        self._players_hand_infos_to_add[jplayer]["chi"] = chi_availables
            for jplayer in self._players_hand_infos_to_add:
                self.add_hand_info_to_player(
                    jplayer, hand_infos_to_add=self._players_hand_infos_to_add[jplayer]
                )

        next_processes = []
        if transition is not None and not transition.check:
            next_processes = transition.events()
        elif self.play_mode in [
            "self_play",
            "blind_play",
            "virtual_play",
            "log_self_play",
            "log_debug_play",
        ]:
            # next event of defg : (reach2)-tuvw, (reach2)-n, (reach2)-ryuukyoku, agari
            # agari
            for j in range(self.num_player - 1):
                jplayer = (iplayer + 1 + j) % self.num_player
                if (
                    self.play_mode not in ["blind_play", "virtual_play"]
                    or jplayer == self.my_player
                ):
                    if (
                        (transition is None or (transition.ron & (1 << (j + 1))))
                        and not self.players[jplayer].is_furiten
                        and not self.players[jplayer].is_temp_furiten
                    ):
                        agari_availables = self.compute_agari_availables(
                            jplayer, iplayer, thrown_tile, "ron"
                        )
                        if len(agari_availables) > 0:
                            next_processes.append(
                                ("agari", jplayer, agari_availables[0])
                            )
                elif self.play_mode == "virtual_play" and jplayer != self.my_player:
                    next_processes.append(("agari", jplayer, (iplayer, "ron")))
            # reach2
            if self.players[iplayer].is_ready_to_reach:
                next_processes.append(("reach", iplayer, 2))
                if self.check_reach4():
                    next_processes.append(("ryuukyoku", "reach4"))
            # kaze4
            if self.check_kaze4(iplayer):
                next_processes.append(("ryuukyoku", "kaze4"))
            # kan4
            if self.num_kan == 4 and self.check_kan4():
                next_processes.append(("ryuukyoku", "kan4"))
            # ryuukyoku, nm
            if self.remain_tile_num == 0:  # ryuukyoku
                draw = transition.exhaustive if transition is not None else None
                if draw is None or draw[2]:
                    nm_players = self.compute_nm_players()
                    if len(nm_players) > 0:
                        ryuukyoku_scores = self.compute_nm_scores(nm_players)
                        next_processes.append(("ryuukyoku", "nm", ryuukyoku_scores))
                    else:
                        if self.play_mode not in ["blind_play", "virtual_play"]:
                            tenpai_players = self.compute_tenpai_players()
                            ryuukyoku_scores = self.compute_ryuukyoku_scores(
                                tenpai_players
                            )
                            next_processes.append(("ryuukyoku", "", ryuukyoku_scores))
                        else:
                            next_processes.append(("ryuukyoku", ""))
                    if draw is not None and (
                        bool(nm_players) != draw[0]
                        or not np.array_equal(ryuukyoku_scores, draw[1])
                    ):
                        raise ValueError("WU exhaustive draw payment mismatch")
                else:
                    next_processes.append(
                        ("ryuukyoku", "nm" if draw[0] else "", draw[1])
                    )
            # n
            if transition is not None:
                next_processes.extend(transition.claims)
            elif self.remain_tile_num > 0:
                for j in range(self.num_player - 1):
                    jplayer = (iplayer + 1 + j) % self.num_player
                    if (
                        self.play_mode not in ["blind_play", "virtual_play"]
                        or jplayer == self.my_player
                    ):
                        if not self.players[jplayer].is_reached:
                            pon_availables = self.compute_pon_availables(
                                jplayer, iplayer, thrown_tile
                            )
                            if len(pon_availables) > 0:
                                next_processes.append(
                                    ("n", "pon", jplayer, pon_availables)
                                )
                                if self.num_kan < 4:
                                    daiminkan_availables = (
                                        self.compute_daiminkan_availables(
                                            jplayer, iplayer, thrown_tile
                                        )
                                    )
                                    if len(daiminkan_availables) > 0:
                                        next_processes.append(
                                            (
                                                "n",
                                                "daiminkan",
                                                jplayer,
                                                daiminkan_availables,
                                            )
                                        )
                    elif (
                        self.play_mode == "virtual_play"
                        and iplayer == self.my_player
                        and not self.players[jplayer].is_reached
                    ):
                        next_processes.append(
                            ("n", "pon", jplayer, (iplayer, thrown_tile))
                        )
                jplayer = (iplayer + 1) % self.num_player
                if (
                    self.play_mode not in ["blind_play", "virtual_play"]
                    or jplayer == self.my_player
                ):
                    if not self.players[jplayer].is_reached:
                        chi_availables = self.compute_chi_availables(
                            jplayer, iplayer, thrown_tile
                        )
                        if len(chi_availables) > 0:
                            next_processes.append(("n", "chi", jplayer, chi_availables))
                elif (
                    self.play_mode == "virtual_play"
                    and iplayer == self.my_player
                    and not self.players[jplayer].is_reached
                ):
                    next_processes.append(("n", "chi", jplayer, (iplayer, thrown_tile)))
            # tuvw
            next_processes.append(("tuvw", (iplayer + 1) % self.num_player))

        # set conditions
        self.players[iplayer].last_rinshan = False
        self.players[iplayer].last_tsumoed = False
        self.players[iplayer].last_minkanned = False
        self.players[iplayer].last_chi = -1
        self.players[iplayer].last_pon = -1

        self.players[iplayer].is_first = False
        self.players[iplayer].is_ippatsu = False
        if transition is not None and not transition.check:
            transition.apply_flags()
            return next_processes
        player = self.players[iplayer]
        if (
            not (player.is_reached and not player.is_ready_to_reach)
            and not player.is_tsumo_giri
        ):
            player.safe_tile_types.clear()
        if (
            self.play_mode not in ["blind_play", "virtual_play"]
            or iplayer == self.my_player
        ):
            self.players[iplayer].is_temp_furiten = False
            if not self.players[iplayer].is_tsumo_giri:
                self.players[iplayer].is_furiten = (
                    transition.furiten
                    if transition is not None
                    else self.check_player_is_furiten(iplayer)
                )
            elif thrown_tile // 4 in self.players[iplayer].waiting_type:
                # Unlike the legacy engine, account for a declined tsumo.
                # The wait is unchanged, but this discard just entered the river.
                self.players[iplayer].is_furiten = True

        for j in range(self.num_player - 1):
            jplayer = (iplayer + 1 + j) % self.num_player
            self.players[jplayer].safe_tile_types.append(thrown_tile // 4)
            if (
                self.play_mode not in ["blind_play", "virtual_play"]
                or jplayer == self.my_player
            ) and (
                thrown_tile // 4 in self.players[jplayer].waiting_type
            ):  # temp furiten
                if self.players[jplayer].is_reached:
                    self.players[jplayer].is_furiten = True
                else:
                    self.players[jplayer].is_temp_furiten = True

        if transition is not None:
            transition.check_events(next_processes)
        return next_processes

    def win_payments(self, seat, source, basic, types, values, *, first):
        """Payment vector in hundreds, shared by a public quote and settlement."""
        pao_base = None
        if self.rules.split_liability and self.players[seat].pao_who >= 0:
            pao_base = 80 * sum(
                int(v) // 13
                for k, v in zip(types, values, strict=True)
                if k in (39, 49)
            )
        return self.compute_score(
            seat, source, basic, use_sticks=first, pao_base=pao_base
        )

    def ends_after_win(self, scores, next_round, next_honba, dealer):
        """Common test for an actual win and a single-winner projection."""
        return bool(
            next_round >= self.max_num_round
            or (
                next_round >= self.num_round
                and np.max(scores) >= self.target_score
                and (next_honba == 0 or np.argmax(scores) == dealer)
            )
            or (
                next_round == self.num_round - 1
                and np.max(scores) >= self.target_score
                and next_honba >= 1
                and np.argmax(scores) == dealer
            )
            or np.min(scores) < 0
        )

    def process_agari(self, event_agaris, *, settlements=None, native=None):
        # who, from_who, fu, yaku_style, yaku_types, yaku_values, uradora_indicators are used

        if self.play_mode == "log_play":  # data acquire
            # 1. add late hand info
            self._players_late_hand_infos_to_add = defaultdict(dict)
            agari_players = []
            agari_from_who = -1
            for event_agari in event_agaris:
                _, iplayer, (agari_from_who, _, _, _, _, _), _ = event_agari
                agari_players.append(iplayer)
                if iplayer == agari_from_who:
                    self._players_late_hand_infos_to_add[iplayer]["tsumo_done"] = True
                else:
                    self._players_late_hand_infos_to_add[iplayer]["ron_done"] = (
                        self.agari_tile
                    )
            for jplayer in range(self.num_player):
                if (
                    jplayer in self._players_hand_infos_to_add
                    and "chi" in self._players_hand_infos_to_add[jplayer]
                    and jplayer not in agari_players
                ):  # remove chi from player
                    assert jplayer == (agari_from_who + 1) % self.num_player
                    self._players_late_hand_infos_to_add[jplayer]["chi_remove"] = True
                if (
                    jplayer in self._players_hand_infos_to_add
                    and "pon" in self._players_hand_infos_to_add[jplayer]
                    and jplayer not in agari_players
                ):  # remove pon from player
                    self._players_late_hand_infos_to_add[jplayer]["pon_remove"] = True
                if (
                    jplayer in self._players_hand_infos_to_add
                    and "daiminkan" in self._players_hand_infos_to_add[jplayer]
                    and jplayer not in agari_players
                ):  # remove daiminkan from player
                    self._players_late_hand_infos_to_add[jplayer][
                        "daiminkan_remove"
                    ] = True
            for jplayer in self._players_late_hand_infos_to_add:
                self.add_late_hand_info_to_player(
                    jplayer, self._players_late_hand_infos_to_add[jplayer]
                )
            # 2. add hand info

        last_chin = self.oya
        abort_triple = len(event_agaris) == 3 and not self.rules.triple_ron
        if not abort_triple:
            chin_is_agari = False
            for iagari, event_agari in enumerate(event_agaris):
                (
                    _,
                    iplayer,
                    (
                        agari_from_who,
                        basic_score,
                        fu,
                        yaku_style,
                        yaku_types,
                        yaku_values,
                    ),
                    uradora_indicators,
                ) = event_agari

                quote = native[0][iagari] if native is not None else None
                verify = native is not None and native[1]
                if iplayer == self.oya:
                    chin_is_agari = True

                if self.play_mode == "self_play":
                    assert basic_score > 0
                if basic_score > 0:
                    assert self.play_mode in ["self_play", "virtual_play"]
                    if self.play_mode != "virtual_play" or iplayer == self.my_player:
                        self.uradora_indicators = uradora_indicators[:]
                        assert len(self.uradora_indicators) > 0
                        self.uradoras = [
                            self.compute_dora_tile_type(tile)
                            for tile in self.uradora_indicators
                        ]
                        if self.players[iplayer].is_reached and yaku_style == "yaku":
                            if quote is None or verify:
                                if iplayer != agari_from_who:  # ron / chakan
                                    self.players[iplayer].hand.append(self.agari_tile)
                                _num_dora, num_uradora, _num_akadora = (
                                    self.compute_player_dora_num(iplayer)
                                )
                                del self.players[iplayer].hand[-1]
                                if verify and num_uradora != quote[6]:
                                    raise ValueError("WU ura count mismatch")
                            else:
                                num_uradora = int(quote[6])
                                if iplayer == agari_from_who:
                                    del self.players[iplayer].hand[-1]
                            if num_uradora > 0:
                                assert 53 not in yaku_types
                                yaku_types = yaku_types[:]
                                yaku_values = yaku_values[:]
                                yaku_values.append(num_uradora)
                                yaku_types.append(53)
                                value = self.compute_value(yaku_style, yaku_values)
                                basic_score, _ = self.compute_basic_score(value, fu)
                else:
                    assert basic_score == -1
                    value = self.compute_value(yaku_style, yaku_values)
                    basic_score, _ = self.compute_basic_score(value, fu)

                if quote is None or verify:
                    round_scores = self.win_payments(
                        iplayer,
                        agari_from_who,
                        basic_score,
                        yaku_types,
                        yaku_values,
                        first=iagari == 0,
                    )

                    if verify and (
                        round(basic_score * 100) != quote[4]
                        or not np.array_equal(round_scores, quote[:4])
                    ):
                        raise ValueError("WU settlement mismatch")
                else:
                    basic_score = int(quote[4]) / 100
                    round_scores = quote[:4]

                # Save the final scoring inputs, after ura and before clearing
                # the sticks. In a double ron only the first win gets bonuses.
                if settlements is not None and self.play_mode == "self_play":
                    han = int(sum(yaku_values))
                    yakuman = yaku_style == "yakuman"
                    if quote is None or verify:
                        _, limit = self.compute_basic_score(
                            self.compute_value(yaku_style, yaku_values), fu
                        )
                        if verify and limit != quote[5]:
                            raise ValueError("WU score limit mismatch")
                    else:
                        limit = int(quote[5])
                    honba = 300 * self.combo if iagari == 0 else 0
                    pot = 1000 * self.reach_stick if iagari == 0 else 0
                    received = int(round_scores[iplayer]) * 100
                    settlements[iplayer] = {
                        "han": None if yakuman else han,
                        "fu": None if yakuman else int(fu),
                        "yakuman": han // 13 if yakuman else 0,
                        "limit": limit,
                        "yaku": [
                            (int(k), int(v))
                            for k, v in zip(yaku_types, yaku_values, strict=True)
                        ],
                        "hand_points": received - pot - honba,
                        "honba_points": honba,
                        "pot": pot,
                        "received": received,
                        "payments": [max(0, -int(p) * 100) for p in round_scores],
                    }
                self.player_scores += round_scores
                self.reach_stick = 0

                self.players[iplayer].is_agari = True
                self.players[agari_from_who].is_agari_by_who = True
                self.players[iplayer].agari_score = int(np.ceil(basic_score * 4))

            if chin_is_agari:
                self.combo += 1
            else:
                self.combo = 0
                self.oya = (self.oya + 1) % self.num_player
                self.current_round += 1

            if self.play_mode in ["self_play", "log_play", "log_self_play"]:
                for iplayer in range(self.num_player):
                    self.add_agari_info(iplayer)

        next_processes = []
        if self.play_mode in [
            "self_play",
            "blind_play",
            "virtual_play",
            "log_self_play",
            "log_debug_play",
        ]:
            if abort_triple:
                next_processes.append(
                    (
                        "ryuukyoku",
                        "ron3",
                    )
                )
            elif self.ends_after_win(
                self.player_scores, self.current_round, self.combo, last_chin
            ):
                next_processes.append(("owari",))
            else:
                next_processes.append(("init",))
            #    print(self.game_type, self.max_num_round, self.num_round, self.current_round, last_chin, self.combo, self.player_scores)

        return next_processes

    def process_ryuukyoku(self, event_ryuukyoku):
        # only type and round_scores are used
        _, ryuukyoku_type, round_scores, chin_is_tenpai = event_ryuukyoku

        if self.play_mode == "log_play":  # data acquire
            # 1. add late hand info
            self._players_late_hand_infos_to_add = defaultdict(dict)
            if ryuukyoku_type == "yao9":
                iplayer = self._yao9_player
                self._players_late_hand_infos_to_add[iplayer]["yao9_done"] = True
            for jplayer in self._players_late_hand_infos_to_add:
                self.add_late_hand_info_to_player(
                    jplayer, self._players_late_hand_infos_to_add[jplayer]
                )
            # 2. add hand info

        if ryuukyoku_type == "nm" or ryuukyoku_type == "":
            assert self.remain_tile_num == 0
            self.player_scores += np.array(round_scores)

        self.combo += 1

        last_chin = self.oya
        if self.play_mode in [
            "self_play",
            "log_play",
            "log_self_play",
            "log_debug_play",
        ]:
            chin_is_tenpai = True
            if ryuukyoku_type in ["", "nm"] and not self.check_player_is_tenpai(
                last_chin
            ):
                chin_is_tenpai = False

        if not chin_is_tenpai:
            self.oya = (self.oya + 1) % self.num_player
            self.current_round += 1

        if self.play_mode in ["self_play", "log_play", "log_self_play"]:
            for iplayer in range(self.num_player):
                self.add_agari_info(iplayer)

        next_processes = []
        if self.play_mode in [
            "self_play",
            "blind_play",
            "virtual_play",
            "log_self_play",
            "log_debug_play",
        ]:
            if ryuukyoku_type not in ["", "nm"]:
                next_processes.append(("init",))
            elif (
                self.current_round >= self.max_num_round
                or self.current_round >= self.num_round
                and (
                    (
                        np.max(self.player_scores) >= self.target_score
                        and not chin_is_tenpai
                    )
                    or (
                        np.max(self.player_scores) >= self.target_score
                        and chin_is_tenpai
                        and np.argmax(self.player_scores) == last_chin
                    )
                )
                or self.current_round == self.num_round - 1
                and (
                    np.max(self.player_scores) >= self.target_score
                    and chin_is_tenpai
                    and np.argmax(self.player_scores) == last_chin
                )
                or np.min(self.player_scores) < 0
            ):
                next_processes.append(("owari",))
            else:
                next_processes.append(("init",))
            #    print(self.game_type, self.max_num_round, self.num_round, self.current_round, last_chin, self.combo, self.player_scores)

        return next_processes

    # These processes have no next process

    def process_un(self, event_un):
        _, iplayer, names = event_un

        if len(names) > 0:
            self.player_names = np.array(names)
            for iplayer in range(self.num_player):
                self.players[iplayer].is_connected = True
        else:
            self.players[iplayer].is_connected = True

    def process_bye(self, event_bye):
        _, iplayer = event_bye

        self.players[iplayer].is_connected = False

    def process_dora(self, event_dora):
        _, dora_indicator = event_dora

        self.dora_indicators.append(dora_indicator)
        self.doras.append(self.compute_dora_tile_type(self.dora_indicators[-1]))
        self.remain_tile_type_nums[self.dora_indicators[-1] // 4] -= 1
        assert self.remain_tile_type_nums[self.dora_indicators[-1] // 4] >= 0
        # next event : tuvw, defg, dora

    def process_reach(self, event_reach):
        _, iplayer, step = event_reach

        if step == 1:
            assert not self.players[iplayer].is_reached
            self.players[iplayer].is_ready_to_reach = True
            self.players[iplayer].is_reached = True
            if self.players[iplayer].is_first:
                self.players[iplayer].is_double_reached = True
            # next event : defg
        else:
            assert step == 2
            assert self.players[iplayer].is_reached
            self.players[iplayer].is_ippatsu = True
            self.player_scores[iplayer] -= 10
            self.reach_stick += 1
            self.players[iplayer].is_ready_to_reach = False
            # next event : tuvw, chi, pon, ryuukyoku, daiminkan

    def add_tile_to_player(self, iplayer, new_tile):
        self.players[iplayer].hand.append(new_tile)

    def throw_tile_from_player(self, iplayer, thrown_tile, *, transition=None):
        reach_available = self.players[iplayer].is_reach_available
        # reach_available = self.check_reach_available(iplayer) # computed before throw.

        # 0. Add hand info
        if self.play_mode == "log_play":  # data acquire
            self.add_hand_info_to_player(iplayer, thrown_tile)

        # 1. Add tile to thrown tiles
        self.players[iplayer].thrown.append(thrown_tile)
        self.players[iplayer].thrown_is_called.append(False)
        self.players[iplayer].thrown_is_reached.append(
            self.players[iplayer].is_ready_to_reach
        )
        # TEST for virtual_play is this needed?
        self.remain_tile_type_nums[thrown_tile // 4] -= 1
        assert self.remain_tile_type_nums[thrown_tile // 4] >= 0

        if (
            self.play_mode not in ["blind_play", "virtual_play"]
            or iplayer == self.my_player
        ):
            # 2. Remove tile from hand
            assert thrown_tile in self.players[iplayer].hand
            if transition is not None:
                self.players[iplayer].hand = transition.hand
            else:
                tile_index = self.players[iplayer].hand.index(thrown_tile)
                del self.players[iplayer].hand[tile_index]
                self.players[iplayer].hand = sorted(self.players[iplayer].hand)  # sort

            # 3. Set waiting tile types
            if (
                self.players[iplayer].is_reached
                and not self.players[iplayer].is_ready_to_reach
            ):  # Player is reached previous
                assert self.players[iplayer].is_tsumo_giri
            if not self.players[iplayer].is_tsumo_giri:
                if transition is None:
                    self.acquire_waiting_tile_types(iplayer)
                else:
                    self.players[iplayer].waiting_type = transition.waiting
                    self._waiting_prices(iplayer)
                self.players[iplayer].is_furiten = (
                    transition.furiten
                    if transition is not None
                    else self.check_player_is_furiten(iplayer)
                )
            if self.players[iplayer].is_ready_to_reach:
                assert self.check_player_is_tenpai(iplayer)

        if self.play_mode == "log_play" and self.check_player_is_tenpai(iplayer):
            do_reach = self.players[iplayer].is_ready_to_reach
            assert reach_available or (not do_reach)
            if reach_available:
                late_hand_infos_to_add = {}
                late_hand_infos_to_add["reach"] = (thrown_tile, do_reach)
                self.add_late_hand_info_to_player(iplayer, late_hand_infos_to_add)

            waiting_score_np = np.array(self.players[iplayer].waiting_score)
            if np.all(waiting_score_np == 0):
                mean_score = 0
            else:
                mean_score = int(
                    np.round(np.mean(waiting_score_np[waiting_score_np > 0]))
                )
            hand_infos_to_add = {}
            hand_infos_to_add["score"] = mean_score
            self.add_hand_info_to_player(iplayer, hand_infos_to_add=hand_infos_to_add)

        # 5. Add thrown info
        if self.play_mode in [
            "self_play",
            "blind_play",
            "virtual_play",
            "log_play",
            "log_self_play",
        ]:
            jplayer = self.players[iplayer].opponent
            self.add_thrown_info_to_player(iplayer, jplayer, thrown_tile)

    def arrange_player_tiles(self, iplayer):
        self.players[iplayer].hand = sorted(self.players[iplayer].hand)

    def compute_player_is_tenpai(self, iplayer):
        return self.compute_hand_is_tenpai(self.players[iplayer].hand)

    def compute_hand_is_tenpai(self, hand):
        tile_type_keep_nums = np.zeros((NUM_TILE_TYPE,), dtype="int32")
        for tile in hand:
            tile_type_keep_nums[tile // 4] += 1
        waiting_type = self.acquire_waiting_tile_types_from_keep_nums(
            tile_type_keep_nums, multiple_return=False
        )
        return len(waiting_type) > 0

    def acquire_waiting_tile_types(self, iplayer):
        hand = [t // 4 for t in self.players[iplayer].hand]
        tile_type_keep_nums = np.zeros((NUM_TILE_TYPE,), dtype="int32")
        for tile_type in hand:
            tile_type_keep_nums[tile_type] += 1
        self.players[
            iplayer
        ].waiting_type = self.acquire_waiting_tile_types_from_keep_nums(
            tile_type_keep_nums, multiple_return=True
        )

        return self._waiting_prices(iplayer)

    def _waiting_prices(self, iplayer):
        self.players[iplayer].waiting_score = []
        self.players[iplayer].waiting_limit = []
        for tile_type in self.players[iplayer].waiting_type:
            agari_type = "ron"
            agari_tile = tile_type * 4 + 1  # avoid akadora
            self.players[iplayer].hand.append(agari_tile)  # temporal hand
            value, fu, _agari, _yaku_style, _yaku_values, _yaku_types = (
                self.compute_best_agari(iplayer, agari_tile, agari_type)
            )
            basic_score, limit = self.compute_basic_score(value, fu)
            score = int(np.ceil(basic_score * 4))  # compute ron score
            del self.players[iplayer].hand[-1]
            self.players[iplayer].waiting_score.append(score)
            self.players[iplayer].waiting_limit.append(limit)

        return self.players[iplayer].waiting_type

    def acquire_waiting_tile_types_from_keep_nums(
        self, tile_type_keep_nums, multiple_return=True
    ):
        return waits(tile_type_keep_nums, multiple_return)

    def check_agari_from_keep_nums(self, tile_type_keep_nums):
        return is_win(tile_type_keep_nums)
