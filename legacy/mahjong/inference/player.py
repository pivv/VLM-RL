"""Inference portion of the legacy SimpleDeepAIPlayer."""
import numpy as np
import torch
import torch.nn.functional as F
from vlm_rl.envs.mahjong.constants import *

def lengths_to_pos(lengths, len_max, pad=None):
    assert(len(lengths.shape) == 1)
    if pad is None:
        pad = len_max
    ranges = np.arange(len_max, dtype='uint8')
    ranges_expand = np.repeat(ranges.reshape(1, -1), len(lengths), axis=0)
    lengths_expand = np.repeat(lengths.reshape(-1, 1), len_max, axis=1).astype('uint8')
    lengths_mask = (ranges_expand < lengths_expand)
    ranges_expand[np.logical_not(lengths_mask)] = pad
    return ranges_expand

def lengths_to_mask(lengths_all, len_max): # lengths_all: bs x lq
    assert(len(lengths_all.shape) == 2)
    ranges = np.arange(len_max, dtype='uint8')
    ranges_expand = np.repeat(ranges.reshape(1, -1),
        lengths_all.shape[0]*lengths_all.shape[1], axis=0).reshape(lengths_all.shape+(len_max,))
    lengths_all_expand = np.repeat(lengths_all.reshape(lengths_all.shape+(1,)), len_max, axis=2).astype('uint8')
    lengths_all_mask = (ranges_expand < lengths_all_expand)
    return np.logical_not(lengths_all_mask).astype('uint8')
class BaseMahjongPlayer(object):
    def __init__(self, do_meld=True):
        self.do_meld = do_meld

    def play(self, iplayer, mahjong_board, event):
        event_type = event[0]
        assert(event_type in ['defg', 'agari', 'n', 'ryuukyoku'])
        if event_type == 'defg':
            return self.play_reach_and_defg(iplayer, mahjong_board, event)
        elif event_type == 'agari':
            agari_from_who = event[-1][0]
            if iplayer == agari_from_who:
                return self.play_tsumo(iplayer, mahjong_board, event)
            else:
                return self.play_ron(iplayer, mahjong_board, event)
        elif event_type == 'n':
            if not self.do_meld:
                return []
            play_fn = getattr(self, 'play_' + event[1])
            return play_fn(iplayer, mahjong_board, event)
        else:
            assert(event_type == 'ryuukyoku')
            assert(event[1] == 'yao9')
            return self.play_yao9(iplayer, mahjong_board, event)

    def play_reach_and_defg(self, iplayer, mahjong_board, event):
        event_defg = self.play_defg(iplayer, mahjong_board, event)[0]
        if mahjong_board.players[iplayer].is_reach_available:
            thrown_tile = event_defg[2]
            hand = mahjong_board.players[iplayer].hand[:]
            thrown_index = hand.index(thrown_tile)
            del hand[thrown_index]
            if mahjong_board.compute_hand_is_tenpai(hand):
                events_reach = self.play_reach(iplayer, mahjong_board)
                return events_reach + [event_defg]
        return [event_defg]

    def play_reach(self, iplayer, mahjong_board):
        raise NotImplementedError()

    def play_defg(self, iplayer, mahjong_board, event):
        raise NotImplementedError()

    def play_tsumo(self, iplayer, mahjong_board, event):
        raise NotImplementedError()

    def play_ron(self, iplayer, mahjong_board, event):
        raise NotImplementedError()

    def play_chi(self, iplayer, mahjong_board, event):
        raise NotImplementedError()

    def play_pon(self, iplayer, mahjong_board, event):
        raise NotImplementedError()

    def play_daiminkan(self, iplayer, mahjong_board, event):
        raise NotImplementedError()

    def play_chakan(self, iplayer, mahjong_board, event):
        raise NotImplementedError()

    def play_ankan(self, iplayer, mahjong_board, event):
        raise NotImplementedError()

    def play_yao9(self, iplayer, mahjong_board, event):
        raise NotImplementedError()

class SimpleDeepAIPlayer(BaseMahjongPlayer):
    def __init__(self, device, netHand, netThrown0, netThrown1, is_greedy=True, do_meld=True):
        super(SimpleDeepAIPlayer, self).__init__(do_meld)
        self.device = device
        self.netHand = netHand
        self.netThrown0 = netThrown0
        self.netThrown1 = netThrown1
        self.is_greedy = is_greedy

        self._prob_reach = None

        #self.netHand.eval()
        #self.netThrown0.eval()
        #self.netThrown1.eval()
        #torch.set_grad_enabled(False)

        self.reset_local_variables()


    def reset_local_variables(self):
        self.safe_tile_types_all = None
        self.prob_tenpai_all = None
        self.probs_waiting_all = None
        self.ypred_score_all = None
        self.ypred_mean_score_all = None
        self.ypred_my_hand_all = None
        self.prob_next_use_call_all = None
        self.probs_next_call_type_all = None
        self.probs_next_thrown_all = None
        self.prob_win_tsumo_all = None
        self.prob_win_ron_all = None
        self.prob_lose_all = None
        self.thrown_feature_batch = None
        self.ypred_mean_score = None
        self.probs_chied = None
        self.probs_poned = None
        self.prob_win_tsumo = None
        self.prob_win_ron = None
        self.prob_lose = None

    def acquire_basic_hand_data(self, basic_hand_infos, mask_hand_infos):
        assert(len(basic_hand_infos) == 1)
        lengths_hand_train = np.array([len(basic_hand_info) for basic_hand_info in basic_hand_infos]).astype('int')
        len_max = np.max(lengths_hand_train)
        assert(len_max > 0)
        pos_hand_train = lengths_to_pos(lengths_hand_train, len_max, PAD_HAND)
        temp_range = np.arange(len(basic_hand_infos))

        xinit_hand_train = np.array(basic_hand_infos)
        assert(xinit_hand_train.shape == (1, len_max, HAND_TILE_INFO_DIMENSION))
        hand_tiles_train = xinit_hand_train[:, :, 0]
        #hand_aka_infos_train = xinit_hand_train[:, :, 6]
        x_hand_train = np.zeros((1, len_max, HAND_TILE_INFO_DIMENSION+NUM_TILE_TYPE-1), dtype='uint8')
        assert(np.max(xinit_hand_train[:, :, 0]) < NUM_TILE_TYPE)
        for index_pad in range(len_max):
            x_hand_train[temp_range, index_pad, xinit_hand_train[:, index_pad, 0]] = 1
        x_hand_train[:, :, NUM_TILE_TYPE:] = xinit_hand_train[:, :, 1:]

        mask_hand_train = np.array(mask_hand_infos)
        assert(mask_hand_train.shape == (1, len_max))
        if np.all(mask_hand_train == 1): # cannot throw!! activate all
            mask_hand_train[:] = 0

        return x_hand_train, pos_hand_train, mask_hand_train, hand_tiles_train

    def acquire_basic_thrown_data(self, basic_thrown_infos):
        assert(len(basic_thrown_infos) == 4)
        lengths_thrown_train = np.array([len(basic_thrown_info) for basic_thrown_info in basic_thrown_infos]).astype('int')
        len_max = np.max(lengths_thrown_train)
        assert(len_max > 0)
        pos_thrown_train = lengths_to_pos(lengths_thrown_train, len_max, PAD_THROWN)
        pos_mask_train = (pos_thrown_train == (lengths_thrown_train-1).reshape(-1, 1)).astype('uint8')
        assert(np.all(np.sum(pos_mask_train, axis=-1) == 1))
        temp_range = np.arange(len(basic_thrown_infos))
        for itrain, basic_thrown_info in enumerate(basic_thrown_infos):
            basic_thrown_infos[itrain] += [[-1] * THROWN_TILE_INFO_DIMENSION for _ in range(len_max-len(basic_thrown_info))]

        xinit_thrown_train = np.array(basic_thrown_infos)
        assert(xinit_thrown_train.shape == (4, len_max, THROWN_TILE_INFO_DIMENSION))
        thrown_tiles_train = xinit_thrown_train[:, :, 0]
        #thrown_aka_infos_train = xinit_thrown_train[:, :, 6]
        x_thrown_train = np.zeros((4, len_max, THROWN_TILE_INFO_DIMENSION+NUM_TILE_TYPE+NUM_CALL_TYPE), dtype='uint8')
        assert(np.max(xinit_thrown_train[:, :, 0]) < NUM_TILE_TYPE+1)
        for index_pad in range(len_max):
            x_thrown_train[temp_range, index_pad, xinit_thrown_train[:, index_pad, 0]] = 1
        x_thrown_train[:, :, NUM_TILE_TYPE+1:-NUM_CALL_TYPE-1] = xinit_thrown_train[:, :, 1:-1]
        assert(np.max(xinit_thrown_train[:, :, -1]) <= NUM_CALL_TYPE)
        for index_pad in range(len_max):
            x_thrown_train[temp_range, index_pad, -NUM_CALL_TYPE-1+xinit_thrown_train[:, index_pad, -1]] = 1
        x_thrown_train = x_thrown_train[:, :, :-1]

        return x_thrown_train, pos_thrown_train, pos_mask_train, thrown_tiles_train

    def acquire_hand_meld_data(self, melds_infos):
        assert(len(melds_infos) == 1)
        lengths_meld_train = np.array([len(melds_info) for melds_info in melds_infos]).astype('int')
        len_max = np.max(lengths_meld_train)
        if len_max == 0:
            len_max = 1
        pos_meld_train = lengths_to_pos(lengths_meld_train, len_max, PAD_MELD)
        temp_range = np.arange(len(melds_infos))
        for itrain, melds_info in enumerate(melds_infos):
            melds_infos[itrain] += [[-1] * HAND_MELD_INFO_DIMENSION for _ in range(len_max-len(melds_info))]

        xinit_meld_train = np.array(melds_infos)
        assert(xinit_meld_train.shape == (1, len_max, HAND_MELD_INFO_DIMENSION))
        melds_train = xinit_meld_train[:, :, 0]
        #meld_aka_infos_train = xinit_meld_train[:, :, 2]
        x_meld_train = np.zeros((1, len_max, HAND_MELD_INFO_DIMENSION+NUM_MELD_TYPE-1), dtype='uint8')
        for index_pad in range(len_max):
            x_meld_train[temp_range, index_pad, xinit_meld_train[:, index_pad, 0]] = 1
        x_meld_train[:, :, NUM_MELD_TYPE:] = xinit_meld_train[:, :, 1:]

        return x_meld_train, pos_meld_train, melds_train

    def acquire_thrown_meld_data(self, melds_infos, lengths_all_melds_infos, mask_melds_infos):
        assert(len(melds_infos) == 4)
        len_max_thrown = int(np.max([len(lengths_all_melds_info) for lengths_all_melds_info in lengths_all_melds_infos]))
        for itrain, lengths_all_melds_info in enumerate(lengths_all_melds_infos):
            lengths_all_melds_infos[itrain] += [0] * (len_max_thrown-len(lengths_all_melds_info))
        lengths_all_meld_train = np.array(lengths_all_melds_infos)
        assert(lengths_all_meld_train.shape == (4, len_max_thrown))
        lengths_meld_train = np.array([len(melds_info) for melds_info in melds_infos]).astype('int')
        len_max = np.max(lengths_meld_train)
        if len_max == 0:
            len_max = 1
        mask_meld_train = lengths_to_mask(lengths_all_meld_train, len_max)
        pos_meld_train = lengths_to_pos(lengths_meld_train, len_max, PAD_CUM_MELD)
        temp_range = np.arange(len(melds_infos))
        for itrain, melds_info in enumerate(melds_infos):
            melds_infos[itrain] += [[-1] * CUM_MELD_INFO_DIMENSION for _ in range(len_max-len(melds_info))]

        # meld info
        xinit_meld_train = np.array(melds_infos)
        assert(xinit_meld_train.shape == (4, len_max, CUM_MELD_INFO_DIMENSION))
        x_meld_train = np.zeros((4, len_max, CUM_MELD_INFO_DIMENSION+NUM_MELD_TYPE-1), dtype='uint8')
        for index_pad in range(len_max):
            x_meld_train[temp_range, index_pad, xinit_meld_train[:, index_pad, 0]] = 1
        x_meld_train[:, :, NUM_MELD_TYPE:] = xinit_meld_train[:, :, 1:]

        # meld mask info
        for itrain, mask_melds_info in enumerate(mask_melds_infos):
            mask_melds_infos[itrain] += [[0] * 8 for _ in range(len_max_thrown-len(mask_melds_info))]
        more_mask_meld_train = np.array(mask_melds_infos)[:, :, :len_max]
        assert(more_mask_meld_train.shape == (4, len_max_thrown, len_max))
        mask_meld_train = (mask_meld_train + more_mask_meld_train > 0).astype('uint8')
        assert(np.all(np.sum(mask_meld_train == 0, axis=-1) <= 4))

        melds_train = xinit_meld_train[:, :, 0] # do not remove chakan at this time for convenience
        #meld_aka_infos_train = xinit_meld_train[:, :, 2]

        return x_meld_train, pos_meld_train, mask_meld_train, melds_train

    def thrown_inputs(self, iplayer, mahjong_board):
        device = self.device

        for j in range(NUM_PLAYER):
            jplayer = (iplayer+j)%NUM_PLAYER
            assert(len(mahjong_board.players[jplayer].thrown_infos) == len(mahjong_board.players[jplayer].thrown)+1)

        thrown_infos = [mahjong_board.players[(iplayer+j)%NUM_PLAYER].thrown_infos for j in range(NUM_PLAYER)]
        melds_infos = [mahjong_board.acquire_player_cum_melds_info((iplayer+j)%NUM_PLAYER) for j in range(NUM_PLAYER)]
        basic_thrown_infos = [[thrown_info_one[:THROWN_TILE_INFO_DIMENSION] for
            thrown_info_one in thrown_info] for thrown_info in thrown_infos]
        lengths_all_melds_infos = [[thrown_info_one[THROWN_TILE_INFO_DIMENSION] for
            thrown_info_one in thrown_info] for thrown_info in thrown_infos]
        mask_melds_infos = [[thrown_info_one[THROWN_TILE_INFO_DIMENSION+1:] for
            thrown_info_one in thrown_info] for thrown_info in thrown_infos]

        x_thrown_batch, pos_thrown_batch, pos_mask_batch, thrown_tiles_batch = \
            self.acquire_basic_thrown_data(basic_thrown_infos)
        x_meld_batch, pos_meld_batch, mask_meld_batch, melds_batch = \
            self.acquire_thrown_meld_data(melds_infos, lengths_all_melds_infos, mask_melds_infos)

        melds_batch[mask_meld_batch[pos_mask_batch == 1] == 1] = -1 # remove chakan at this time
        assert(np.all(np.sum(melds_batch >= 0, axis=-1) <= 4))

        x_thrown_batch = torch.FloatTensor(x_thrown_batch).to(device)
        pos_thrown_batch = torch.LongTensor(pos_thrown_batch).to(device)
        pos_mask_batch = torch.BoolTensor(pos_mask_batch).to(device)
        x_meld_batch = torch.FloatTensor(x_meld_batch).to(device)
        pos_meld_batch = torch.LongTensor(pos_meld_batch).to(device)
        mask_meld_batch = torch.BoolTensor(mask_meld_batch).to(device)

        x_round_batch = np.array([mahjong_board.acquire_round_info((iplayer+j)%NUM_PLAYER) for
            j in range(NUM_PLAYER)])
        x_round_batch = x_round_batch[:, :-1] # remove last dimension
        x_remain_batch = np.array([mahjong_board.acquire_remain_info(iplayer)] * NUM_PLAYER) # use my hand
        x_safe_batch = np.array([mahjong_board.acquire_player_furiten_info((iplayer+j)%NUM_PLAYER,
            use_temp_furiten=True) for j in range(NUM_PLAYER)])

        x_round_batch = torch.FloatTensor(x_round_batch).to(device)
        x_remain_batch = torch.FloatTensor(x_remain_batch).to(device)
        x_safe_batch = torch.FloatTensor(x_safe_batch).to(device)

        inputs = (x_round_batch, x_meld_batch, pos_meld_batch, mask_meld_batch,
            x_thrown_batch, pos_thrown_batch, x_remain_batch, x_safe_batch)
        return inputs, pos_mask_batch, thrown_tiles_batch, melds_batch

    def predict_thrown(self, iplayer, mahjong_board):
        inputs, pos_mask_batch, thrown_tiles_batch, melds_batch = self.thrown_inputs(iplayer, mahjong_board)
        x_safe_batch = inputs[-1]
        _, _, logit_tenpai_batch, logits_waiting_batch, \
            ypred_score_batch, ypred_mean_score_batch, logit_win_batch = self.netThrown0(*inputs)

        _, _, ypred_my_hand_batch, logit_next_use_call_batch, \
            logits_next_call_type_batch, logits_next_thrown_batch, \
            logit_win_tsumo_batch, logit_win_ron_batch, logit_lose_batch = self.netThrown1(*inputs)

        safe_tile_types_all = x_safe_batch
        logit_tenpai_all = logit_tenpai_batch[pos_mask_batch]
        logits_waiting_all = logits_waiting_batch[pos_mask_batch]
        ypred_score_all = ypred_score_batch[pos_mask_batch]
        ypred_mean_score_all = ypred_mean_score_batch[pos_mask_batch]
        logit_win_all = logit_win_batch[pos_mask_batch]
        ypred_my_hand_all = ypred_my_hand_batch[pos_mask_batch]
        logit_next_use_call_all = logit_next_use_call_batch[pos_mask_batch]
        logits_next_call_type_all = logits_next_call_type_batch[pos_mask_batch]
        logits_next_thrown_all = logits_next_thrown_batch[pos_mask_batch]
        logit_win_tsumo_all = logit_win_tsumo_batch[pos_mask_batch]
        logit_win_ron_all = logit_win_ron_batch[pos_mask_batch]
        logit_lose_all = logit_lose_batch[pos_mask_batch]

        prob_tenpai_all = torch.sigmoid(logit_tenpai_all)
        probs_waiting_all = torch.sigmoid(logits_waiting_all)
        prob_win_all = torch.sigmoid(logit_win_all)
        prob_next_use_call_all = F.sigmoid(logit_next_use_call_all)
        probs_next_call_type_all = F.softmax(logits_next_call_type_all, dim=-1)
        probs_next_thrown_all = F.softmax(logits_next_thrown_all, dim=-1)
        prob_win_tsumo_all = F.sigmoid(logit_win_tsumo_all)
        prob_win_ron_all = F.sigmoid(logit_win_ron_all)
        prob_lose_all = F.sigmoid(logit_lose_all)

        self.safe_tile_types_all = safe_tile_types_all.cpu().detach()
        self.prob_tenpai_all = prob_tenpai_all.cpu().detach()
        self.probs_waiting_all = probs_waiting_all.cpu().detach()
        self.ypred_score_all = ypred_score_all.cpu().detach()
        self.ypred_mean_score_all = ypred_mean_score_all.cpu().detach()
        self.ypred_my_hand_all = ypred_my_hand_all.cpu().detach()
        self.prob_next_use_call_all = prob_next_use_call_all.cpu().detach()
        self.probs_next_call_type_all = probs_next_call_type_all.cpu().detach()
        self.probs_next_thrown_all = probs_next_thrown_all.cpu().detach()
        self.prob_win_tsumo_all = prob_win_tsumo_all.cpu().detach()
        self.prob_win_ron_all = prob_win_ron_all.cpu().detach()
        self.prob_lose_all = prob_lose_all.cpu().detach()

        return thrown_tiles_batch, melds_batch, \
            prob_tenpai_all, probs_waiting_all, \
            ypred_score_all, ypred_mean_score_all, prob_win_all, \
            ypred_my_hand_all, prob_next_use_call_all, \
            probs_next_call_type_all, probs_next_thrown_all, \
            prob_win_tsumo_all, prob_win_ron_all, prob_lose_all

    def acquire_thrown_feature(self, iplayer, mahjong_board):
        device = self.device

        thrown_tiles_all, melds_all, \
            prob_tenpai_all, probs_waiting_all, \
            ypred_score_all, ypred_mean_score_all, prob_win_all, \
            ypred_my_hand_all, prob_next_use_call_all, \
            probs_next_call_type_all, probs_next_thrown_all, \
            prob_win_tsumo_all, prob_win_ron_all, prob_lose_all = self.predict_thrown(iplayer, mahjong_board)

        is_chin_batch = np.array([int((iplayer+1+j)%NUM_PLAYER == mahjong_board.oya) for
            j in range(NUM_PLAYER-1)])
        score_diff_batch = np.array([mahjong_board.player_scores[(iplayer+1+j)%NUM_PLAYER] -
            mahjong_board.player_scores[iplayer] for j in range(NUM_PLAYER-1)]).astype('float32')
        score_diff_batch[score_diff_batch > 0] = np.log(score_diff_batch[score_diff_batch > 0])
        score_diff_batch[score_diff_batch < 0] = -np.log(-score_diff_batch[score_diff_batch < 0])
        is_reach_batch = np.array([int(mahjong_board.players[(iplayer+1+j)%NUM_PLAYER].is_reached) for
            j in range(NUM_PLAYER-1)])
        is_ippatsu_batch = np.array([int(mahjong_board.players[(iplayer+1+j)%NUM_PLAYER].is_ippatsu) for
            j in range(NUM_PLAYER-1)])

        thrown_tile_vector_batch = np.zeros((NUM_PLAYER-1, NUM_TILE_TYPE), dtype='int')
        for j in range(NUM_PLAYER-1):
            for tile_type in thrown_tiles_all[1+j, 1:]: # 0 related to NUM_TILE_TYPE
                if tile_type >= 0:
                    assert(tile_type < NUM_TILE_TYPE)
                    thrown_tile_vector_batch[j, tile_type] += 1
        meld_vector_batch = np.zeros((NUM_PLAYER-1, NUM_MELD_TYPE), dtype='int')
        for j in range(NUM_PLAYER-1):
            for meld in melds_all[1+j]:
                if meld >= 0:
                    meld_vector_batch[j, meld] += 1

        is_chin_batch = torch.FloatTensor(is_chin_batch).to(device).view(-1, 1)
        score_diff_batch = torch.FloatTensor(score_diff_batch).to(device).view(-1, 1)
        is_reach_batch = torch.FloatTensor(is_reach_batch).to(device).view(-1, 1)
        is_ippatsu_batch = torch.FloatTensor(is_ippatsu_batch).to(device).view(-1, 1)
        thrown_tile_vector_batch = torch.FloatTensor(thrown_tile_vector_batch).to(device)
        meld_vector_batch = torch.FloatTensor(meld_vector_batch).to(device)

        thrown_feature_batch = torch.cat([is_chin_batch, score_diff_batch, is_reach_batch, is_ippatsu_batch,
            prob_tenpai_all[1:].view(-1, 1), probs_waiting_all[1:], ypred_score_all[1:],
            ypred_mean_score_all[1:].view(-1, 1), prob_win_all[1:].view(-1, 1),
            ypred_my_hand_all[1:], prob_next_use_call_all[1:].view(-1, 1),
            probs_next_call_type_all[1:], probs_next_thrown_all[1:],
            prob_win_tsumo_all[1:].view(-1, 1), prob_win_ron_all[1:].view(-1, 1), prob_lose_all[1:].view(-1, 1),
            thrown_tile_vector_batch, meld_vector_batch], dim=1)
        assert(thrown_feature_batch.size(0) == 3 and thrown_feature_batch.size(1) == 359)
        thrown_feature_batch = thrown_feature_batch.unsqueeze(0)
        self.thrown_feature_batch = thrown_feature_batch.cpu().detach()
        #self.thrown_feature_batch = thrown_feature_batch

        return thrown_feature_batch

    def predict_hand(self, iplayer, mahjong_board, predict_type=None):
        device = self.device

        basic_hand_infos = [mahjong_board.acquire_player_basic_hand_info(iplayer)]
        mask_hand_infos = [mahjong_board.acquire_player_mask_hand_info(iplayer)]
        melds_infos = [mahjong_board.acquire_player_melds_info(iplayer)]

        x_hand_batch, pos_hand_batch, mask_hand_batch, _ = self.acquire_basic_hand_data(basic_hand_infos, mask_hand_infos)
        x_meld_batch, pos_meld_batch, _ = self.acquire_hand_meld_data(melds_infos)

        x_hand_batch = torch.FloatTensor(x_hand_batch).to(device)
        pos_hand_batch = torch.LongTensor(pos_hand_batch).to(device)
        mask_hand_batch = torch.BoolTensor(mask_hand_batch).to(device)
        x_meld_batch = torch.FloatTensor(x_meld_batch).to(device)
        pos_meld_batch = torch.LongTensor(pos_meld_batch).to(device)

        x_round_batch = np.array([mahjong_board.acquire_round_info(iplayer)])
        x_round_batch = x_round_batch[:, :-1] # remove last dimension
        x_remain_batch = np.array([mahjong_board.acquire_remain_info(iplayer)])
        x_furiten_batch = np.array([mahjong_board.acquire_player_furiten_info(iplayer, use_temp_furiten=False)])

        x_round_batch = torch.FloatTensor(x_round_batch).to(device)
        x_remain_batch = torch.FloatTensor(x_remain_batch).to(device)
        x_furiten_batch = torch.FloatTensor(x_furiten_batch).to(device)

        if self.thrown_feature_batch is None: # When only this function is called
            thrown_feature_batch = self.acquire_thrown_feature(iplayer, mahjong_board)
            self.thrown_feature_batch = None
        else: # When acquire_thrown_feature is called individually
            thrown_feature_batch = self.thrown_feature_batch.to(device)

        #start_time = time.time()
        _, logits_throw_index_batch, logit_tsumo_batch, logits_ron_batch, \
            logits_chi_batch, logit_pon_batch, \
            logit_chakan_batch, logit_daiminkan_batch, logit_ankan_batch, logit_yao9_batch, \
            ypred_mean_score_batch, logit_reach_batch, logits_chied_batch, logits_poned_batch, \
            logit_win_tsumo_batch, logit_win_ron_batch, logit_lose_batch, \
            logits_next_tile_batch, ypred_value_batch = self.netHand(
            x_round_batch, x_meld_batch, pos_meld_batch, x_hand_batch, pos_hand_batch, mask_hand_batch,
            x_remain_batch, x_furiten_batch, thrown_feature_batch)
        #end_time = time.time()
        #elapsed_time = end_time - start_time
        #print('Elapsed time: %f seconds'%(elapsed_time))

        probs_throw_index = F.softmax(logits_throw_index_batch[0], dim=-1).cpu().detach()
        prob_tsumo = F.sigmoid(logit_tsumo_batch[0]).cpu().detach()
        probs_ron = F.sigmoid(logits_ron_batch[0]).cpu().detach()
        probs_chi = F.sigmoid(logits_chi_batch[0]).cpu().detach()
        prob_pon = F.sigmoid(logit_pon_batch[0]).cpu().detach()
        prob_chakan = F.sigmoid(logit_chakan_batch[0]).cpu().detach()
        prob_daiminkan = F.sigmoid(logit_daiminkan_batch[0]).cpu().detach()
        prob_ankan = F.sigmoid(logit_ankan_batch[0]).cpu().detach()
        prob_yao9 = F.sigmoid(logit_yao9_batch[0]).cpu().detach()
        ypred_mean_score = ypred_mean_score_batch[0].cpu().detach()
        prob_reach = F.sigmoid(logit_reach_batch[0]).cpu().detach()
        probs_chied = F.sigmoid(logits_chied_batch[0]).cpu().detach()
        probs_poned = F.sigmoid(logits_poned_batch[0]).cpu().detach()
        prob_win_tsumo = F.sigmoid(logit_win_tsumo_batch[0]).cpu().detach()
        prob_win_ron = F.sigmoid(logit_win_ron_batch[0]).cpu().detach()
        prob_lose = F.sigmoid(logit_lose_batch[0]).cpu().detach()

        self.ypred_mean_score = ypred_mean_score
        self.probs_chied = probs_chied
        self.probs_poned = probs_poned
        self.prob_win_tsumo = prob_win_tsumo
        self.prob_win_ron = prob_win_ron
        self.prob_lose = prob_lose

        if predict_type == 'reach': # process in 'defg'
            pass
        elif predict_type == 'defg':
            return (probs_throw_index.numpy(), prob_reach.numpy()) # 14
        elif predict_type == 'tsumo':
            return prob_tsumo.numpy() # scalar
        elif predict_type == 'ron':
            return probs_ron.numpy() # 14 * 5
        elif predict_type == 'chi':
            return probs_chi.numpy() # 14 * 4
        elif predict_type == 'pon':
            return prob_pon.numpy() # 14
        elif predict_type == 'daiminkan':
            return prob_daiminkan.numpy() # 14
        elif predict_type == 'chakan':
            return prob_chakan.numpy() # 14
        elif predict_type == 'ankan':
            return prob_ankan.numpy() # 14
        elif predict_type == 'yao9':
            return prob_yao9.numpy() # scalar
        else:
            assert(predict_type is None)

    def play_reach(self, iplayer, mahjong_board):
        # prob is already computed when considering defg.
        #if self.is_test: # always reach
        #    return [('reach', iplayer, 1)]
        prob = self._prob_reach
        if self.is_greedy:
            prob = float(prob >= 0.5)
        do_reach = int(np.random.random_sample() < prob)
        if do_reach == 1:
            return [('reach', iplayer, 1)]
        else:
            return []

    def play_defg(self, iplayer, mahjong_board, event):
        hand = mahjong_board.players[iplayer].hand
        if mahjong_board.players[iplayer].is_reached: # should tsumo-giri
            thrown_tile = hand[-1]
            return [('defg', iplayer, thrown_tile, None)]
        probs_defg, prob_reach = self.predict_hand(iplayer, mahjong_board, 'defg')
        if self.is_greedy:
            probs = np.zeros((14,), dtype='float')
            probs[np.argmax(probs_defg)] = 1.
        else:
            probs = probs_defg
        throw_index = np.random.choice(len(probs), p=probs)
        thrown_tile = hand[throw_index]
        self._prob_reach = prob_reach[throw_index]
        return [('defg', iplayer, thrown_tile, None)]

    def play_tsumo(self, iplayer, mahjong_board, event):
        prob = self.predict_hand(iplayer, mahjong_board, 'tsumo')
        if self.is_greedy:
            prob = float(prob >= 0.5)
        do_tsumo = int(np.random.random_sample() < prob)
        if do_tsumo == 1:
            return [event]
        else:
            return []

    def play_ron(self, iplayer, mahjong_board, event):
        hand = mahjong_board.players[iplayer].hand
        hand_array = np.array(hand)
        agari_tile = mahjong_board.agari_tile
        probs_init = self.predict_hand(iplayer, mahjong_board, 'ron') # 14 * 5
        prob = 1.
        if np.sum(hand_array//4 == agari_tile//4) > 0:
            prob = min(prob, np.min(probs_init[hand_array//4 == agari_tile//4, 2]))
        if agari_tile//4 < 27:
            if (agari_tile//4)%9 >= 1 and np.sum(hand_array//4 == agari_tile//4-1) > 0:
                prob = min(prob, np.min(probs_init[hand_array//4 == agari_tile//4-1, 3]))
            if (agari_tile//4)%9 >= 2 and np.sum(hand_array//4 == agari_tile//4-2) > 0:
                prob = min(prob, np.min(probs_init[hand_array//4 == agari_tile//4-2, 4]))
            if (agari_tile//4)%9 <= 7 and np.sum(hand_array//4 == agari_tile//4+1) > 0:
                prob = min(prob, np.min(probs_init[hand_array//4 == agari_tile//4+1, 1]))
            if (agari_tile//4)%9 <= 6 and np.sum(hand_array//4 == agari_tile//4+2) > 0:
                prob = min(prob, np.min(probs_init[hand_array//4 == agari_tile//4+2, 0]))
        if self.is_greedy:
            prob = float(prob >= 0.5)
        do_ron = int(np.random.random_sample() < prob)
        if do_ron == 1:
            return [event]
        else:
            return []

    def play_chi(self, iplayer, mahjong_board, event):
        def decide_to_chi(chi_type, probs):
            if self.is_greedy:
                #if self.is_test:
                #    pass
                #else:
                probs = (probs >= 0.5).astype('int') # greedy
            chi_flag = False
            #chi_flag = True
            for prob in probs[chi_type-1:chi_type+1]:
                #if np.random.random_sample() < 1. - prob:
                if np.random.random_sample() < prob:
                    chi_flag = True
                    #chi_flag = False
                    break
            if not chi_flag:
                return 0
            else:
                return chi_type
        def compete_two_chi_types(chi_type_1, chi_type_2, probs):
            prob_1 = probs[chi_type_1-1] * probs[chi_type_1]
            prob_2 = probs[chi_type_2-1] * probs[chi_type_2]
            if prob_1 >= prob_2:
                return decide_to_chi(chi_type_1, probs)
            else:
                return decide_to_chi(chi_type_2, probs)

        hand = mahjong_board.players[iplayer].hand
        hand_array = np.array(hand)
        chi_availables = event[3]
        call_tile = chi_availables[0][2][chi_availables[0][1]]

        probs_init = self.predict_hand(iplayer, mahjong_board, 'chi') # 14 * 4
        type_availables = [False] * 3
        probs = np.array([0.] * 4)
        for (meld_from_who, meld_called, meld_tiles) in chi_availables:
            type_availables[meld_called] = True
        chi_univs = (hand_array//4 == call_tile//4+2, hand_array//4 == call_tile//4+1,
            hand_array//4 == call_tile//4-1, hand_array//4 == call_tile//4-2)
        if type_availables[0]:
            assert(np.sum(chi_univs[0]) > 0)
            probs[0] = np.max(probs_init[chi_univs[0], 0])
        if type_availables[0] or type_availables[1]:
            assert(np.sum(chi_univs[1]) > 0)
            probs[1] = np.max(probs_init[chi_univs[1], 1])
        if type_availables[1] or type_availables[2]:
            assert(np.sum(chi_univs[2]) > 0)
            probs[2] = np.max(probs_init[chi_univs[2], 2])
        if type_availables[2]:
            assert(np.sum(chi_univs[3]) > 0)
            probs[3] = np.max(probs_init[chi_univs[3], 3])
        type_available_num = np.sum(type_availables)
        if type_available_num == 1:
            chi_type = 1 + np.argmax(type_availables)
            do_chi_pred = decide_to_chi(chi_type, probs)
        elif type_available_num == 2:
            assert(type_availables[1])
            chi_type_1 = 2
            if type_availables[0]:
                chi_type_2 = 1
            else:
                assert(type_availables[2])
                chi_type_2 = 3
            do_chi_pred = compete_two_chi_types(chi_type_1, chi_type_2, probs)
        else:
            assert(type_available_num == 3)
            if probs[0] < 0.5 and probs[0] <= probs[3]:
                do_chi_pred = compete_two_chi_types(2, 3, probs)
            elif probs[3] < 0.5 and probs[3] <= probs[0]:
                do_chi_pred = compete_two_chi_types(2, 1, probs)
            else:
                assert(probs[0] >= 0.5 and probs[3] >= 0.5)
                do_chi_pred = compete_two_chi_types(1, 3, probs)
        chi_index = -1
        if do_chi_pred >= 1:
            tile1 = hand_array[chi_univs[do_chi_pred-1]][np.argmax(probs_init[chi_univs[do_chi_pred-1], do_chi_pred-1])]
            tile2 = hand_array[chi_univs[do_chi_pred]][np.argmax(probs_init[chi_univs[do_chi_pred], do_chi_pred])]
            for ichi, (meld_from_who, meld_called, meld_tiles) in enumerate(chi_availables):
                if set(meld_tiles) == set([tile1, tile2, call_tile]):
                    chi_index = ichi
                    break
            assert(chi_index >= 0)
        if chi_index == -1:
            return []
        else:
            return [('n', 'chi', iplayer, chi_availables[chi_index])]

    def play_pon(self, iplayer, mahjong_board, event):
        hand = mahjong_board.players[iplayer].hand
        hand_array = np.array(hand)
        pon_availables = event[3]
        call_tile = pon_availables[0][2][pon_availables[0][1]]

        prob_init = self.predict_hand(iplayer, mahjong_board, 'pon') # 14
        pon_univ = hand_array//4 == call_tile//4
        assert(np.sum(pon_univ) >= 2)
        prob = np.max(prob_init[pon_univ])
        if self.is_greedy:
            #if self.is_test:
            prob = float(prob >= 0.377)
            #else:
            #    prob = float(prob >= 0.5)
        do_pon = int(np.random.random_sample() < prob)
        pon_index = -1
        if do_pon == 1:
            argsort_tiles = hand_array[pon_univ][np.argsort(prob_init[pon_univ])]
            tile1 = argsort_tiles[-1]
            tile2 = argsort_tiles[-2]
            for ipon, (meld_from_who, meld_called, meld_tiles) in enumerate(pon_availables):
                if set(meld_tiles) == set([tile1, tile2, call_tile]):
                    pon_index = ipon
                    break
            assert(pon_index >= 0)
        if pon_index == -1:
            return []
        else:
            return [('n', 'pon', iplayer, pon_availables[pon_index])]

    def play_daiminkan(self, iplayer, mahjong_board, event):
        hand = mahjong_board.players[iplayer].hand
        hand_array = np.array(hand)
        daiminkan_availables = event[3]
        assert(len(daiminkan_availables) == 1)
        call_tile = daiminkan_availables[0][2][daiminkan_availables[0][1]]

        prob_init = self.predict_hand(iplayer, mahjong_board, 'daiminkan') # 14
        daiminkan_univ = hand_array//4 == call_tile//4
        assert(np.sum(daiminkan_univ) == 3)
        prob = np.max(prob_init[daiminkan_univ])
        if self.is_greedy:
            prob = float(prob >= 0.5)
        do_daiminkan = int(np.random.random_sample() < prob)

        if do_daiminkan == 0:
            return []
        else:
            return [('n', 'daiminkan', iplayer, daiminkan_availables[0])]

    def play_chakan(self, iplayer, mahjong_board, event):
        hand = mahjong_board.players[iplayer].hand
        chakan_availables = event[3]

        prob_init = self.predict_hand(iplayer, mahjong_board, 'chakan') # 14
        chakan_index = -1
        for ichakan, (meld_from_who, meld_called, meld_tiles) in enumerate(chakan_availables):
            prob = prob_init[hand.index(meld_tiles[-1])]
            if self.is_greedy:
                prob = float(prob >= 0.5)
            do_chakan = int(np.random.random_sample() < prob)
            if do_chakan:
                chakan_index = ichakan
                break
        if chakan_index == -1:
            return []
        else:
            return [('n', 'chakan', iplayer, chakan_availables[chakan_index])]

    def play_ankan(self, iplayer, mahjong_board, event):
        hand = mahjong_board.players[iplayer].hand
        hand_array = np.array(hand)
        ankan_availables = event[3]

        prob_init = self.predict_hand(iplayer, mahjong_board, 'ankan') # 14
        ankan_index = -1
        for iankan, (meld_from_who, meld_called, meld_tiles) in enumerate(ankan_availables):
            ankan_univ = hand_array//4 == meld_tiles[0]//4
            assert(np.sum(ankan_univ) == 4)
            prob = np.max(prob_init[ankan_univ])
            if self.is_greedy:
                prob = float(prob >= 0.377)
            do_ankan = int(np.random.random_sample() < prob)
            if do_ankan:
                ankan_index = iankan
                break
        if ankan_index == -1:
            return []
        else:
            return [('n', 'ankan', iplayer, ankan_availables[ankan_index])]

    def play_yao9(self, iplayer, mahjong_board, event):
        prob = self.predict_hand(iplayer, mahjong_board, 'yao9')
        if self.is_greedy:
            prob = float(prob >= 0.5)
        do_yao9 = int(np.random.random_sample() < prob)
        if do_yao9 == 1:
            return [('ryuukyoku', 'yao9')]
        else:
            return []



