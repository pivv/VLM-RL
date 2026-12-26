"""Optional MahJax adapter for the local four-seat red-five rules."""

import jax.numpy as jnp
import mahjax
from mahjax.mahjong_4p.constants import DORA_ARRAY


def discard_indicators(state):
    """Match the local process_tuvw queue on an open/added kan.

    The local table offers rinshan wins and further kans before revealing
    the extra indicator, then exposes it to the discarder. Native MahJax
    exposes it on the discard itself. Never change the scoring state.
    """
    r = state.round_state
    legal = state.legal_action_mask
    discard = legal[:37].any() | legal[71]
    optional = legal[37:71].any() | legal[73:].any()
    count = r.n_kan_doras.astype(jnp.int32)
    pending = (count < state.players.n_kan.sum()) & (count < 4)
    show = discard & ~optional & pending & ~state.terminated & ~state.truncated
    index = jnp.minimum(count + 1, 4)
    # Only this indicated tile can become public at this point.
    indicator = r.deck[9 - 2 * index]
    new = r.dora_indicators.at[index].set(indicator)
    return jnp.where(show, new, r.dora_indicators), jnp.where(show, indicator, -1)


class LocalView:
    def __init__(self, game):
        self.init = game.init
        self.step = game.step
        self.num_players = game.num_players
        self.num_actions = game.num_actions
        self._observe = game.observe

    def observe(self, state):
        obs = self._observe(state)
        indicators, extra = discard_indicators(state)
        face = mahjax.Tile.to_tile_type(extra)
        counts = (
            obs["tiles_seen"].at[face.clip(0, 33)].add((extra >= 0).astype(jnp.int8))
        )
        return dict(obs, dora_indicators=indicators, tiles_seen=counts)


def make_game(mode="half", *, local_dora=True):
    if mahjax.__version__ != "0.4.1":
        raise ValueError("revalidate the state/indicator layout before changing MahJax")
    game = mahjax.make(
        "red_4p",
        round_mode=mode,
        order_points=[350, 50, -150, -250] if mode != "single" else [0] * 4,
    )
    return LocalView(game) if local_dora else game


def tokenize(o, *, tile_features=False):
    """Seat-relative public evidence and private tile counts, from observe() only."""
    import jax

    from .model import Tokens

    def face(t):
        return mahjax.Tile.to_tile_type(t.astype(jnp.int32))

    own = o["hand"]
    types = jnp.arange(34)
    seats = jnp.arange(4)
    draw, target = face(o["last_draw"]), face(o["target"])
    player, action, drawn = o["action_history"].astype(jnp.int32)
    turn = jnp.arange(action.size) + 1
    discard = (drawn >= 0) & (player >= 0)
    owner = seats[:, None] == player[None, :]
    latest = jnp.where(owner, turn, 0).max(-1)
    declaration = jnp.where(owner & (action == 72), turn, 0).max(-1)
    river = jnp.where(discard, face(action), 34)
    last = jnp.zeros((4, 35), jnp.int32).at[player.clip(0), river].max(turn)[:, :34]
    after = last.max(0)[None, :]
    passed = (declaration[:, None] > 0) & (after > declaration[:, None])
    safe = (last > 0) | passed | (after > latest[:, None])
    meld_action, meld_tile, source = o["melds"]
    exposed = jax.nn.one_hot(face(meld_tile), 34).sum(1)
    indicators = face(o["dora_indicators"])
    dora = jax.nn.one_hot(
        jnp.where(indicators >= 0, DORA_ARRAY[indicators], -1), 34
    ).sum(0)
    # Keep the red identity of the current draw and offer even when the
    # player also holds a non-red five of the same suit.
    drawn_tile = (types == draw) * jnp.where(o["last_draw"] >= 34, 2.0, 1.0)
    offered_tile = (types == target) * jnp.where(o["target"] >= 34, 2.0, 1.0)
    sh = o["discard_shanten"].astype(jnp.float32)
    waits = jnp.maximum(o["discard_can_win"], 0).astype(jnp.float32)
    tiles = jnp.concatenate(
        (
            jnp.eye(34),
            jnp.stack(
                (
                    own / 4,
                    o["is_red"],
                    drawn_tile,
                    offered_tile,
                    o["tiles_seen"] / 4,
                    dora,
                    sh.min(-1) / 8,
                    (waits @ (4 - o["tiles_seen"])) / 32,
                ),
                axis=1,
            ),
            sh / 14,
            waits,
            last.T / 100,
            safe.T,
            exposed.T,
        ),
        axis=-1,
    )
    if tile_features:
        from .ukeire import tile_context

        tiles = jnp.concatenate((tiles, tile_context(own, o["tiles_seen"])), axis=-1)
    players = jnp.concatenate(
        (
            jnp.eye(4),
            jnp.stack(
                (
                    (o["scores"] - 250) / 250,
                    o["riichi"],
                    o["ippatsu"],
                    o["is_hand_concealed"],
                    seats == o["last_player"],
                    latest / 100,
                    ((o["seat_wind"] + seats) % 4) == 0,
                ),
                axis=1,
            ),
            (meld_action + 1) / 87.0,
            (source + 1) / 4.0,
        ),
        axis=1,
    )
    context = jnp.stack(
        (
            o["round"] / 12,
            o["round_limit"] / 12,
            o["honba"] / 5,
            o["kyotaku"] / 4,
            o["wall_remaining"] / 70,
            o["shanten_count"] / 8,
            o["furiten"],
            o["is_discard_node"],
            o["seat_wind"] / 3,
            o["prevalent_wind"] / 3,
        )
    )
    # 0..36 hand discards, 37..70 kans, 71 drawn discard. Calls refer to
    # the offered tile. Keep special and red actions separately identifiable.
    a = jnp.arange(87)
    kind = jnp.select([a < 34, a < 37, a <= 70], [0, 1, 2], default=a - 68)
    obj = jnp.select(
        [a < 37, a <= 70, (a == 71) | (a == 73), (a >= 74) & (a <= 83)],
        [face(a), a - 37, draw, target],
        default=-1,
    )
    return Tokens(context, players, tiles, jax.nn.one_hot(kind, 19), obj)
