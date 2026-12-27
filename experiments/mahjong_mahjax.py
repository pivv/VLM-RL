"""Evaluate the official MahJax red_4p_ppo_v0 weights on local Tenhou tables.

Optional dependency: mahjax 0.4.1 with JAX and Flax. The local engine presents
separate offers and combines riichi with a discard. This is an adapter benchmark,
not a reproduction of MahJax's native evaluator.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from experiments.mahjong_duel import verify
from experiments.mahjong_mixed import load
from experiments.mahjong_pair_report import pair_results
from experiments.mahjong_pairs import play_match
from experiments.mahjong_vs_sl import choose_greedy
from play.mahjong.model import CHECKPOINTS, load_models
from play.mahjong.table import Table
from vlm_rl.envs.mahjong.constants import AKADORAS
from vlm_rl.envs.mahjong.hands import waits

MODEL = "red_4p_ppo_v0"
TSUMOGIRI, RIICHI, TSUMO, RON, PON, KAN, CHI, PASS, ABORT = (
    71,
    72,
    73,
    74,
    75,
    77,
    78,
    84,
    85,
)


def tile(t):
    return 34 + AKADORAS.index(t) if t in AKADORAS else t // 4


def meld(kind, tiles, called):
    if kind in ("ankan", "chakan"):
        return 37 + tiles[0] // 4
    if kind == "daiminkan":
        return KAN
    red = any(t in AKADORAS and t != called for t in tiles)
    if kind == "pon":
        return PON + red
    if kind != "chi":
        raise ValueError(kind)
    return CHI + 2 * (called // 4 - min(tiles) // 4) + red


def counts(tiles):
    return np.bincount([t // 4 for t in tiles], minlength=34)


def public_inputs(o, furiten, *, declaring=False):
    """Build the official feature function's arguments from the acting seat only."""
    if o.game_type != 169 or o.rules != "tenhou":
        raise ValueError("expected four-player red Tenhou hanchan")
    order = [(o.seat + j) % 4 for j in range(4)]
    seats = [o.seats[i] for i in order]
    hand = counts(o.hand)
    red = counts(set(o.hand).intersection(AKADORAS))
    visible = set(o.hand) | set(o.indicators)
    events = []
    previous = target = -1
    groups = [[] for _ in range(4)]
    for m in o.history:
        seat = (m.seat - o.seat) % 4
        visible.update(m.tiles)
        if m.kind in ("discard", "riichi"):
            if m.kind == "riichi":
                events.append((seat, RIICHI, -1))
            events.append((seat, tile(m.tiles[0]), int(m.drawn)))
            previous = seat
            target = tile(m.tiles[0])
        else:
            called = m.tiles[m.called] if m.called >= 0 else m.tiles[0]
            action = meld(m.kind, m.tiles, called)
            events.append((seat, action, -1))
            face = called // 4 if m.kind in ("ankan", "chakan") else tile(called)
            group = (action, face, (m.source - m.seat) % 4)
            if m.kind == "chakan":
                i = next(
                    i
                    for i, x in enumerate(groups[seat])
                    if x[0] in (PON, PON + 1) and x[1] in [tile(t) for t in m.tiles]
                )
                groups[seat][i] = group
                previous = seat
                target = tile(m.tiles[-1])
            else:
                groups[seat].append(group)
    if declaring:
        events.append((0, RIICHI, -1))
    history = np.full((3, 200), -1)
    if events:
        history[:, : len(events)] = np.array(events).T
    melds = np.full((3, 4, 4), -1)
    for j, gs in enumerate(groups):
        if gs:
            melds[:, j, : len(gs)] = np.array(gs).T
    draw = tile(o.hand[-1]) if o.drawn else -1
    discard = len(o.hand) % 3 == 2
    ready = np.zeros(34, dtype=int)
    if not discard or o.drawn:
        ready[waits(counts(o.hand[:-1]) if o.drawn else hand)] = 1
    fields = {
        "hand": hand,
        "is_red": red,
        "last_draw": draw,
        "can_win": ready,
        "furiten": furiten,
        "is_discard_node": discard,
        "melds": melds,
        "action_history": history,
        "scores": [o.scores[s] for s in order],
        "round": o.round_index,
        "round_limit": 7,
        "honba": o.honba,
        "kyotaku": o.sticks,
        "prevalent_wind": o.round_index // 4,
        "seat_wind": (o.seat - o.dealer) % 4,
        "dora_indicators": [tile(t) for t in o.indicators]
        + [-1] * (5 - len(o.indicators)),
        "ippatsu": [p.ippatsu for p in seats],
        "riichi": [p.reached for p in seats],
        "is_hand_concealed": [all(m[0] == "ankan" for m in p.melds) for p in seats],
        "wall_remaining": o.remaining,
        "tiles_seen": counts(visible),
        "target": -1 if discard else target,
        "last_player": previous,
    }
    return {k: np.asarray(v, dtype=np.int32) for k, v in fields.items()}


def official(cache):
    import jax
    import jax.numpy as jnp
    import mahjax
    from mahjax.common.hand import Hand
    from mahjax.common.shanten import Shanten

    network = mahjax.make_baseline_model(MODEL, download_dir=str(cache))

    @jax.jit
    def infer(fields):
        h = fields["hand"]
        obs = dict(
            fields,
            shanten_count=Shanten.number(h),
            discard_shanten=Shanten.detailed_discard_shanten(h),
            discard_can_win=jnp.where(
                fields["is_discard_node"] & (h > 0)[:, None], Hand.discard_waits(h), -1
            ),
        )
        return network(obs)[0]

    return infer


def discard_id(o, t):
    return TSUMOGIRI if o.drawn and t == o.hand[-1] else tile(t)


def choose(t, infer):
    o = t.observation
    me = t.board.players[o.seat]
    furiten = bool(me.is_furiten or me.is_temp_furiten)
    scores = np.asarray(infer(public_inputs(o, furiten)))
    if not np.isfinite(scores).all():
        raise ValueError("non-finite MahJax logits")
    if o.choices[0].kind == "discard":
        ordinary = {
            discard_id(o, c.tiles[0]): i
            for i, c in enumerate(o.choices)
            if c.kind == "discard"
        }
        reach = {
            discard_id(o, c.tiles[0]): i
            for i, c in enumerate(o.choices)
            if c.kind == "riichi"
        }
        if reach and scores[RIICHI] > max(scores[a] for a in ordinary):
            scores = np.asarray(infer(public_inputs(o, furiten, declaring=True)))
            return reach[max(reach, key=scores.__getitem__)]
        return ordinary[max(ordinary, key=scores.__getitem__)]
    # A local pass on a draw continues to a discard. MahJax compares these
    # actions to the discards themselves, and has no PASS logit on this node.
    if o.drawn:
        alternatives = [TSUMOGIRI]
        if not o.seats[o.seat].reached:
            alternatives.extend(tile(t) for t in o.hand[:-1])
            # Native arena lanes expose the same eligibility check as the
            # scalar board but do not store its cached per-player flag.
            if t.board.check_reach_available(o.seat):
                alternatives.append(RIICHI)
        no = max(scores[i] for i in alternatives)
    else:
        no = scores[PASS]
    values = [no]
    for c in o.choices[1:]:
        a = {"ron": RON, "tsumo": TSUMO, "yao9": ABORT}.get(c.kind)
        if a is None:
            called = next((x for x in c.tiles if x not in o.hand), None)
            a = meld(c.kind, c.tiles, called)
        values.append(scores[a])
    return int(np.argmax(values))


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path, nargs="?")
    ap.add_argument("--web", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--cache", type=Path, default=Path("runs/mahjax-weights"))
    ap.add_argument("--start", type=int, default=1000080000)
    ap.add_argument("--pairs", type=int, default=10)
    args = ap.parse_args()
    torch.set_num_threads(1)
    if (args.checkpoint is None) != args.web or min(args.pairs, args.workers) < 1:
        ap.error("use a PPO checkpoint or --web and positive worker and pair counts")
    if args.web:
        policy = None
    else:
        cfg = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        begin = cfg["config"]["seed"]
        if max(args.start, begin) < min(
            args.start + args.pairs, begin + cfg["iteration"] * cfg["config"]["batch"]
        ):
            ap.error("use disjoint training and evaluation seeds")
        del cfg
        policy = load(args.checkpoint)
    infer = official(args.cache)
    # Compile the fixed input shapes once before sharing the frozen model.
    np.asarray(infer(public_inputs(Table((), 0, 169).observation, False)))
    models = load_models() if args.web else ()
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "config.json").write_text(
        json.dumps(
            vars(args)
            | {
                "reference": MODEL,
                "web_weights": CHECKPOINTS[:3] if args.web else None,
            },
            default=str,
            indent=2,
        )
    )

    def action(t, ours, step):
        if ours:
            if args.web:
                return t.suggest(), []
            logits = policy.action_logits([t.observation])[0]
            return choose_greedy(t.choices, logits, policy), []
        return choose(t, infer), []

    @torch.inference_mode()
    def match_one(job):
        seed, side = job
        moves = []
        match = play_match(
            Table(models, seed, 169),
            seed,
            side,
            [],
            action,
            moves.append,
            candidate="candidate",
        )
        path = args.out / f"{seed}-{side}.json"
        path.write_text(
            json.dumps({"match": match, "moves": moves}, default=int, allow_nan=False)
        )
        checked = verify(path, seed, side)
        print(seed, side, match["ranks"], flush=True)
        return checked

    pairs = []
    jobs = [(s, j) for s in range(args.start, args.start + args.pairs) for j in (0, 1)]
    # Threads share read-only web weights and JAX executable. Never fork after JAX initialization.
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = pool.map(match_one, jobs)
        for a, b in zip(results, results, strict=True):
            pairs.append([a, b])
            summary = pair_results(pairs, candidate="candidate", baseline="mahjax")
            temp = args.out / "summary.tmp"
            temp.write_text(json.dumps(summary, indent=2))
            temp.replace(args.out / "summary.json")
    print(summary)


if __name__ == "__main__":
    main()
