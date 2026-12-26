"""Bounded supervised replay for Mahjong. No policy decisions or returns are stored."""

import json
import zlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
import torch

from vlm_rl.envs.mahjong import open_yaku, opponents
from vlm_rl.envs.mahjong import turn_forecast as tf
from vlm_rl.envs.mahjong.call_preview import RISK_WIDTH
from vlm_rl.envs.mahjong.policy import KINDS, Encoded


@dataclass(frozen=True)
class Example:
    obs: Encoded
    defense: np.ndarray | None
    opened: np.ndarray | None

    def stratum(self):
        if self.opened is not None and self.obs.offer != KINDS.index("discard"):
            if self.opened.shape[1] == 3 and (self.opened[:, 2] == 1).any():
                return "call_later"
            if (self.opened[:, 1] == 1).any():
                return "call_yaku"
            if (self.opened[:, 0] == 1).any():
                return "call_ready"
            return "call_other"
        if self.defense is not None:
            if (
                self.defense[:3, 1 + opponents.FACES : opponents.SCORE_START] == 1
            ).any():
                return "ron"
            if (self.defense[:3, 0] == 1).any():
                return "opponent_ready"
        if self.opened is not None and (self.opened[:, 0] == 1).any():
            return "open_ready"
        return "other"


def narrow(obs):
    # The policy pads these two integer tables into int64 before embedding.
    # Reject overflow instead of silently aliasing a future feature.
    def pack(a, dtype):
        if a.dtype == dtype:
            return a
        b = a.astype(dtype, copy=False)
        if not np.array_equal(a, b):
            raise OverflowError("observation exceeds compact representation")
        return b

    if obs.tokens.dtype == np.uint8 and obs.choices.dtype == np.int16:
        return obs
    return replace(
        obs, tokens=pack(obs.tokens, np.uint8), choices=pack(obs.choices, np.int16)
    )


def compress(row):
    arrays = [*vars(narrow(row.obs)).values(), row.defense, row.opened]
    layout = [
        [a.dtype.str, a.shape]
        if isinstance(a, np.ndarray)
        else None
        if a is None
        else int(a)
        for a in arrays
    ]
    data = b"".join(a.tobytes() for a in arrays if isinstance(a, np.ndarray))
    return zlib.compress(json.dumps(layout).encode() + b"\n" + data, 1)


def expand(blob):
    header, data = zlib.decompress(blob).split(b"\n", 1)
    values = []
    offset = 0
    for field in json.loads(header):
        if isinstance(field, list):
            dtype, shape = field
            array = np.frombuffer(
                data, dtype, count=int(np.prod(shape)), offset=offset
            ).reshape(shape)
            offset += array.nbytes
            values.append(array)
        else:
            values.append(field)
    if offset != len(data):
        raise ValueError("bad replay layout")
    return Example(Encoded(*values[:-2]), *values[-2:])


@contextmanager
def stage_replay(replay, paths, supervision):
    """Build the next CPU ring while PPO reads the frozen rollout.

    No draws, optimizer updates or checkpoint publications from the worker.
    A staging error aborts the learner before a partial ring can be consumed.
    """
    if replay is None:
        yield None
        return

    def collect():
        start = perf_counter()
        replay.collect(paths, supervision)
        return perf_counter() - start

    with ThreadPoolExecutor(1, thread_name_prefix="wu-replay") as worker:
        task = worker.submit(collect)
        timing = {}
        yield timing
        started = perf_counter()
        timing["replay_collect_seconds"] = task.result()
        timing["replay_wait_seconds"] = perf_counter() - started


class AuxiliaryReplay:
    """FIFO ring. Half uniform draws, half uniform over nonempty label strata."""

    def __init__(self, capacity, seed, *, compact=False):
        self.compact = compact
        if capacity < 1:
            raise ValueError("positive replay capacity required")
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self.rows = []
        self.cursor = 0
        self.strata = np.empty(capacity, dtype="U16")
        # A single observation may contain a new wait and a changed wait
        # against different seats. Do not discard either tag or the ron tags.
        self.stages = np.zeros((capacity, len(tf.STAGES) - 1), dtype=bool)
        self.uncertain_ron = np.zeros(capacity, dtype=bool)

    def tag(self, i, row):
        self.stages[i] = False
        self.uncertain_ron[i] = False
        if row.defense is not None and opponents.has_turns(row.defense.shape[1]):
            stages = row.defense[:3, opponents.STAGE]
            self.stages[i, stages[stages > 0] - 1] = True
            if row.obs.safety is not None:
                # Same tenpai opponent, both labels known, neither tile is
                # publicly safe. Keep the ordinary group and stage tags too.
                labels = row.defense[:3, 1 + opponents.FACES : opponents.SCORE_START]
                unknown = row.obs.safety.T == 0
                self.uncertain_ron[i] = (
                    (row.defense[:3, 0] == 1)
                    & (unknown & (labels == 1)).any(1)
                    & (unknown & (labels == 0)).any(1)
                ).any()

    def add(self, row, *, risk_error=False):
        if row.defense is None and row.opened is None:
            return
        self.strata[self.cursor] = "ron_error" if risk_error else row.stratum()
        self.tag(self.cursor, row)
        if self.compact:
            row = compress(row)
        if self.cursor == len(self.rows):
            self.rows.append(row)
        else:
            self.rows[self.cursor] = row
        self.cursor = (self.cursor + 1) % self.capacity

    def collect(self, paths, supervision):
        # A WU update may contain >1M decisions for a 32K ring. No draw
        # occurs inside collect(). Compress/tag only the surviving suffix,
        # retaining the exact physical slots (including the RNG index order).
        tail = deque(maxlen=self.capacity)
        count = 0
        for path in paths:
            for step in path.steps:
                key = id(step.obs)
                defense = supervision.get(key)
                opened = supervision.get(("open", key))
                if defense is not None or opened is not None:
                    count += 1
                    tail.append((step.obs, defense, opened))
        if count > self.capacity:
            self.cursor = (self.cursor + count) % self.capacity
            # The entire ring is overwritten. Reserve unfilled slots so
            # the first retained row can start anywhere, even on update 1.
            self.rows = [None] * self.capacity
        for obs, defense, opened in tail:
            self.add(
                Example(obs, defense, opened),
                risk_error=supervision.get(("risk_error", id(obs)), False),
            )

    def probabilities(self, *, focus_ron=False):
        if not self.rows:
            raise ValueError("empty replay")
        _, inverse, counts = np.unique(
            self.strata[: len(self.rows)], return_inverse=True, return_counts=True
        )
        stages = self.stages[: len(self.rows)]
        base = 1 / (len(counts) * counts[inverse])
        group = 0.5
        prob = np.full(len(self.rows), 0.5 / len(self.rows))
        if stages.any():
            mass = stages.sum(0)
            prob += 0.25 * (stages / mass.clip(min=1)).sum(1) / np.count_nonzero(mass)
            group -= 0.25
        hard = self.uncertain_ron[: len(self.rows)]
        if focus_ron and hard.any():
            # WQ pilot. Reallocate within the existing budget. The actual
            # mixture below is also used for inverse probability correction.
            prob += 0.1 * hard / hard.sum()
            group -= 0.1
        return prob + group * base

    def update(
        self,
        policy,
        optimizer,
        *,
        steps,
        batch,
        aux_weight,
        call_weight,
        attention=False,
    ):
        if not self.rows:
            return {"replay_size": 0, "replay_draws": 0}
        # The encoder sees the *current* parameters on every forward. Gradients
        # are confined to these predictor modules. Adam must never receive
        # even zero gradients for PPO parameters (momentum would move them).
        modules = []
        if aux_weight:
            head = policy.opponents
            if not head.attention:
                modules.append(head.player)
            modules.extend((head.ready_wait, head.ron))
            if head.points is not None:
                modules.append(head.points)
            if head.rank_changes is not None:
                modules.append(head.rank_changes)
            if head.calls is not None:
                modules.append(head.calls.predict)
            if head.tiles is not None:
                modules.extend((head.tiles.count, head.tiles.adjust, head.tiles.routes))
                if attention:
                    # Optional ablation. Only the observer attention modules.
                    # No replay gradients to public embeddings, actor, critic or Q.
                    modules.extend((head.tiles.read, head.tiles.private_read))
                    if head.tiles.table_read is not None:
                        modules.append(head.tiles.table_read)
            if head.wait_head is not None:
                modules.append(head.wait_head)
            if head.structured:
                modules.append(head.wait_evidence)
        if call_weight:
            modules.append(policy.open_hand.predict)
        params = [p for m in modules for p in m.parameters()]
        focus_ron = getattr(policy, "score_routes", False)
        prob = self.probabilities(focus_ron=focus_ron)
        indices = self.rng.choice(len(prob), size=(steps, batch), p=prob)
        if aux_weight:
            ignored = np.full(head.target_shape, -1, dtype=np.int8)
        metrics = {}
        for ix in indices:
            rows = [expand(self.rows[i]) if self.compact else self.rows[i] for i in ix]
            # Self-normalized inverse sampling probabilities inside each mask.
            weights = 1 / (len(prob) * prob[ix])
            _, _, *pred = policy(
                policy._inputs([r.obs for r in rows]),
                predictions=bool(aux_weight),
                public_predictions=bool(aux_weight and policy.public_players),
                count_predictions=bool(aux_weight and policy.opponent_tiles),
                wait_predictions=bool(aux_weight and policy.wait_profiles),
                call_predictions=bool(call_weight),
                actor_only=True,
            )
            terms = {}
            if aux_weight:
                terms.update(
                    opponents.losses(
                        pred[0],
                        [r.defense if r.defense is not None else ignored for r in rows],
                        weights=weights,
                        public_logits=pred[1] if policy.public_players else None,
                        count_logits=pred[2] if policy.opponent_tiles else None,
                        profiles=pred[3] if policy.wait_profiles else None,
                    )
                )
            if call_weight:
                terms.update(
                    open_yaku.losses(
                        pred[-1], [r.opened for r in rows], weights=weights
                    )
                )
            loss = sum(
                (call_weight if k.startswith("open_") else aux_weight) * v
                for k, v in terms.items()
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward(inputs=params)
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            for k, v in terms.items():
                metrics[k] = metrics.get(k, 0) + v.detach() / steps
        optimizer.zero_grad(set_to_none=True)
        result = {"replay_size": len(prob), "replay_draws": indices.size}
        if focus_ron:
            result["stored.uncertain_ron"] = int(self.uncertain_ron[: len(prob)].sum())
            result["replay_uncertain_ron"] = int(self.uncertain_ron[indices].sum())
        result.update({"replay_" + k: v.item() for k, v in metrics.items()})
        for key in np.unique(self.strata[: len(prob)]):
            result["stored." + key] = int((self.strata[: len(prob)] == key).sum())
            result["sampled." + key] = int((self.strata[indices] == key).sum())
        for j, stage in enumerate(tf.STAGES[1:]):
            if self.stages[: len(prob), j].any():
                result["stored.wait_" + stage] = int(self.stages[: len(prob), j].sum())
                result["sampled.wait_" + stage] = int(self.stages[indices, j].sum())
        return result

    def state_dict(self):
        """Pack variable length fields as columns, readable by weights_only=True."""
        state = {
            "capacity": self.capacity,
            "cursor": self.cursor,
            "rng": self.rng.bit_generator.state,
        }
        errors = np.flatnonzero(self.strata[: len(self.rows)] == "ron_error")
        if len(errors):
            state["ron_error"] = errors.tolist()
        if self.compact:
            state["compact"] = True
        if not self.rows:
            return state
        if self.compact:
            state["packed_lengths"] = torch.tensor(list(map(len, self.rows)))
            state["packed"] = torch.frombuffer(
                bytearray().join(self.rows), dtype=torch.uint8
            )
            return state
        obs = [r.obs for r in self.rows]
        defense_shape = next(
            (r.defense.shape for r in self.rows if r.defense is not None),
            opponents.TARGET_SHAPE,
        )
        state.update(
            state=torch.from_numpy(np.stack([o.state for o in obs])),
            offer=torch.tensor([o.offer for o in obs]),
            lengths=torch.tensor([(len(o.tokens), len(o.choices)) for o in obs]),
            tokens=torch.from_numpy(
                np.concatenate([o.tokens for o in obs]).astype(np.uint8)
            ),
            choices=torch.from_numpy(
                np.concatenate([o.choices for o in obs]).astype(np.int8)
            ),
            defense=torch.from_numpy(
                np.stack(
                    [
                        r.defense
                        if r.defense is not None
                        else np.full(defense_shape, -1, np.int8)
                        for r in self.rows
                    ]
                )
            ),
            opened=torch.from_numpy(
                np.concatenate(
                    [
                        r.opened
                        if r.opened is not None
                        else np.full(
                            (
                                len(r.obs.choices),
                                3 if r.obs.choices.shape[1] > 6 else 2,
                            ),
                            -1,
                            np.int8,
                        )
                        for r in self.rows
                    ]
                )
            ),
        )
        if obs[0].shape is not None:
            state["shape"] = torch.from_numpy(np.stack([o.shape for o in obs]))
        if obs[0].outcomes is not None:
            state["outcomes"] = torch.from_numpy(
                np.concatenate([o.outcomes for o in obs])
            )
            state["outcome_lengths"] = torch.tensor([len(o.outcomes) for o in obs])
        if obs[0].candidates is not None:
            state["candidates"] = torch.from_numpy(
                np.concatenate([o.candidates for o in obs])
            )
        if obs[0].previous is not None:
            state["previous"] = torch.from_numpy(np.stack([o.previous for o in obs]))
        if obs[0].riichi is not None:
            state["riichi"] = torch.from_numpy(np.stack([o.riichi for o in obs]))
        if obs[0].safety is not None:
            state["safety"] = torch.from_numpy(np.stack([o.safety for o in obs]))
        if obs[0].rank_quotes is not None:
            state["rank_quotes"] = torch.from_numpy(
                np.concatenate([o.rank_quotes for o in obs])
            )
        if obs[0].choice_draws is not None:
            state["declaration_cuts"] = torch.from_numpy(
                np.asarray(
                    [
                        (0, 0) if o.declaration_cuts is None else o.declaration_cuts
                        for o in obs
                    ],
                    np.int16,
                )
            )
            state["ippatsu_quotes"] = torch.from_numpy(
                np.concatenate([o.ippatsu_quotes for o in obs])
            )
            if any(o.followup_risk is not None for o in obs):
                state["has_followup_risk"] = torch.tensor(
                    [o.followup_risk is not None for o in obs]
                )
                state["followup_risk"] = torch.from_numpy(
                    np.concatenate(
                        [
                            o.followup_risk
                            if o.followup_risk is not None
                            else np.zeros((len(o.choices), RISK_WIDTH), np.float32)
                            for o in obs
                        ]
                    )
                )
            state["plan_lengths"] = torch.tensor([len(o.choice_draws) for o in obs])
            state["choice_draws"] = torch.from_numpy(
                np.concatenate([o.choice_draws for o in obs])
            )
        if obs[0].draw_faces is not None:
            state["draw_faces"] = torch.from_numpy(
                np.stack([o.draw_faces for o in obs])
            )
        if obs[0].wait_codes is not None:
            state["wait_codes"] = torch.from_numpy(
                np.concatenate([o.wait_codes for o in obs])
            )
        if obs[0].situation is not None:
            state["situation"] = torch.from_numpy(np.stack([o.situation for o in obs]))
        return state

    @classmethod
    def restore(cls, state):
        buf = cls(state["capacity"], 0, compact=state.get("compact", False))
        buf.rng.bit_generator.state = state["rng"]
        if "packed" in state:
            data = state["packed"].numpy()
            offset = 0
            for i, size in enumerate(state["packed_lengths"].tolist()):
                blob = data[offset : offset + size].tobytes()
                buf.rows.append(blob)
                row = expand(blob)
                buf.strata[i] = row.stratum()
                buf.tag(i, row)
                offset += size
            buf.cursor = state["cursor"]
            buf.strata[state.get("ron_error", [])] = "ron_error"
            return buf
        if "lengths" not in state:
            return buf
        a = {k: v.numpy() for k, v in state.items() if isinstance(v, torch.Tensor)}
        # Copy slices into individual arrays so overwritten rows can be freed.
        u = v = w = z = 0
        for i, (nt, nc) in enumerate(a["lengths"]):
            nw = a["outcome_lengths"][i] if "outcomes" in a else 0
            count = int(a["plan_lengths"][i]) if "plan_lengths" in a else 0
            obs = Encoded(
                a["state"][i].copy(),
                a["tokens"][u : u + nt].astype(np.int64),
                a["choices"][v : v + nc].astype(np.int64),
                int(a["offer"][i]),
                a["shape"][i].copy() if "shape" in a else None,
                a["previous"][i].copy() if "previous" in a else None,
                a["candidates"][v : v + nc].copy() if "candidates" in a else None,
                a["outcomes"][w : w + nw].copy() if nw else None,
                a["riichi"][i].copy() if "riichi" in a else None,
                a["safety"][i].copy() if "safety" in a else None,
                a["rank_quotes"][v : v + nc].copy() if "rank_quotes" in a else None,
                a["situation"][i].copy() if "situation" in a else None,
                a["wait_codes"][v + 4 * i : v + 4 * i + 4 + nc].copy()
                if "wait_codes" in a
                else None,
                a["draw_faces"][i].copy() if "draw_faces" in a else None,
                a["choice_draws"][z : z + count].copy() if count else None,
                a["declaration_cuts"][i].copy()
                if "declaration_cuts" in a and a["declaration_cuts"][i, 0]
                else None,
                a["ippatsu_quotes"][w : w + nw].copy()
                if "ippatsu_quotes" in a
                else None,
                a["followup_risk"][v : v + nc].copy()
                if "has_followup_risk" in a and a["has_followup_risk"][i]
                else None,
            )
            defense, opened = a["defense"][i], a["opened"][v : v + nc]
            buf.add(
                Example(
                    obs,
                    defense.copy() if (defense >= 0).any() else None,
                    opened.copy() if (opened >= 0).any() else None,
                )
            )
            w += nw
            z += count
            u += nt
            v += nc
        buf.cursor = state["cursor"]
        buf.strata[state.get("ron_error", [])] = "ron_error"
        return buf
