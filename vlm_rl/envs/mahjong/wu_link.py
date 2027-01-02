"""Label actual WU turns on the table device, before shuffling or GAE cuts."""

import numpy as np
import torch

from . import event_forecast, wu_resident, yaku_distance

HAND_RANK = event_forecast.LABELS.stop + 47
RIVAL_FINAL = slice(HAND_RANK + 1, HAND_RANK + 4)
RIVAL_HAND = slice(RIVAL_FINAL.stop, RIVAL_FINAL.stop + 3)
CONCEALED_YAKU = slice(RIVAL_HAND.stop, RIVAL_HAND.stop + 4)
HIDDEN_DORA = slice(CONCEALED_YAKU.stop, CONCEALED_YAKU.stop + 4)
INTERACTION = HIDDEN_DORA.stop
INTERACTION_WIDTH = 1 + 4 * 24
WIDTH = INTERACTION + INTERACTION_WIDTH


def concealed_targets(linked):
    # The interaction block stays last, including on older replay rows.
    if linked.size(1) < CONCEALED_YAKU.stop + INTERACTION_WIDTH:
        return linked.new_full((len(linked), 4), -1)
    return linked[:, CONCEALED_YAKU]


def dora_targets(linked):
    if linked.size(1) < WIDTH:
        return linked.new_full((len(linked), 4), -1)
    return linked[:, HIDDEN_DORA]


class Timeline:
    def __init__(self, engine, action_outcomes=False, *, interaction=False):
        self.interaction = interaction
        self.action_outcomes = action_outcomes
        self.engine = engine
        self.cursor = wu_resident.zeros(engine, len(engine.states) // 2, 18)
        self.events = []
        self.truth = []
        self.index = {}
        self.retained = []
        self.offset = 0

    def record(self, dispatch, actions, inputs, ids):
        pool = self.engine
        spec = dispatch.specs
        targets = dispatch.targets
        n = len(actions)
        if spec is None or inputs[7].size(2) != 232:
            raise ValueError("missing native WU event data")
        if targets is not None:
            self.index.update((key, self.offset + i) for i, key in ids)
            if getattr(dispatch, "decisions", None) is not None:
                self.retained.append(dispatch.decisions[0] + self.offset)
        if pool.cuda:
            labels = targets.device if targets is not None else spec
            rows = inputs[7].long().contiguous()
        else:
            labels = targets.host if targets is not None else spec
            actions = actions.numpy()
            rows = inputs[7].long().contiguous().numpy()
        events = wu_resident.zeros(pool, n, 113)
        truth = wu_resident.zeros(pool, n, WIDTH, dtype=np.int16)
        if pool.cuda:
            truth.fill_(-1)
        else:
            truth.fill(-1)
        wu_resident.run(
            pool,
            "wu_record",
            n,
            spec,
            actions,
            rows,
            labels,
            self.cursor,
            events,
            truth,
            rows.shape[1],
            yaku_distance.IMMEDIATE,
            self.offset,
            int(targets is not None),
            2 if self.interaction else int(self.action_outcomes),
        )
        self.offset += n
        self.events.append(events)
        self.truth.append(truth)

    def resolve(self):
        pool = self.engine
        cat = torch.cat if pool.cuda else np.concatenate
        events, truth = cat(self.events), cat(self.truth)
        self.events.clear()
        self.truth.clear()
        wu_resident.run(
            pool, "wu_resolve", len(self.cursor), self.cursor, events, truth
        )
        self.truth = truth if pool.cuda else torch.from_numpy(truth)

    def metrics(self):
        # Only calibration logs require a CPU copy. PRISM runs concurrently
        # with this small transfer, not on the path to the next turn.
        ids = torch.as_tensor(list(self.index.values()), dtype=torch.long).to(
            self.truth.device, non_blocking=True
        )
        columns = torch.as_tensor([*range(960, 966), *range(1102, 1145), 1199]).to(
            self.truth.device, non_blocking=True
        )
        values = self.truth.index_select(1, columns).index_select(0, ids)
        self.ready = None
        if values.is_cuda:
            self.log = torch.empty_like(values, device="cpu", pin_memory=True)
            self.log.copy_(values, non_blocking=True)
            self.ready = torch.cuda.current_stream(values.device).record_event()
        else:
            self.log = values

    def finish_metrics(self, supervision):
        from .hand_forecast import Target

        if self.ready:
            self.ready.synchronize()
        for key, row in zip(self.index, self.log.numpy(), strict=True):
            if row[-1]:
                supervision["forecast", key] = Target(
                    (row[6],),
                    0,
                    0,
                    (),
                    row[:3],
                    row[3:6],
                    opponent_results=row[16:49].reshape(3, 11),
                    tsumo_risks=row[7:16].reshape(3, 3),
                    yaku_review=tuple(supervision.pop(("review", key), ())),
                )

    def finish(self, paths):
        rows = [self.index[id(s.obs)] for p in paths for s in p.steps]
        self.index.clear()
        return self.truth.index_select(
            0, torch.as_tensor(rows, device=self.truth.device, dtype=torch.long)
        )


def validate(data, paths, supervision):
    """Explicit compatibility mode only. Ordinary training never reads these back."""
    from . import opponents, wait_profiles

    for row, s in zip(
        data.cpu().numpy(), (s for p in paths for s in p.steps), strict=True
    ):
        key = id(s.obs)
        y = supervision.get(key)
        if y is not None:
            np.testing.assert_array_equal(row[:820].reshape(4, 205), y)
            for j, seat in enumerate(y[[3, 0, 1, 2]]):
                if seat[0] != 1:
                    continue
                counts = tuple(seat[opponents.COUNT_START : opponents.COUNT_START + 34])
                for f in np.flatnonzero(seat[1:35] == 1):
                    assert row[824 + j * 34 + f] == wait_profiles.shape_code(
                        counts, int(f)
                    )
        else:
            assert np.all(row[:820] == -1)
        opened = supervision.get(("open", key))
        np.testing.assert_array_equal(
            row[820:823], opened[s.action] if opened is not None else [-1] * 3
        )
        assert row[823] == supervision.get(("rank", key), -1)
        if ("hand_rank", key) in supervision:
            assert row[HAND_RANK] == supervision["hand_rank", key]
        for label, columns in (
            ("rival_final", RIVAL_FINAL),
            ("rival_hand", RIVAL_HAND),
        ):
            if (label, key) in supervision:
                np.testing.assert_array_equal(row[columns], supervision[label, key])
        t = supervision.get(("forecast", key))
        assert row[1199] == int(t is not None)
        if t is None:
            continue
        np.testing.assert_array_equal(row[960:963], t.discards)
        np.testing.assert_array_equal(row[963:966], t.opponents)
        np.testing.assert_array_equal(
            row[966:1102].reshape(4, 34),
            [[(int(b) >> f) & 1 for f in range(34)] for b in t.later_calls],
        )
        assert row[1102] == t.result[0]
        np.testing.assert_array_equal(row[1103:1112].reshape(3, 3), t.tsumo_risks)
        np.testing.assert_array_equal(row[1112:1145].reshape(3, 11), t.opponent_results)
        price = row[1145:1196].reshape(3, 17).astype(np.int64)
        price[:, 2] = np.where(price[:, 2] < 0, -1, price[:, 2] * 100)
        np.testing.assert_array_equal(price, t.opponent_scores)
        np.testing.assert_array_equal(row[1196:1199], t.turns)
        np.testing.assert_array_equal(row[event_forecast.LABELS], t.meld_goals)
        np.testing.assert_array_equal(row[CONCEALED_YAKU], t.concealed_yaku)
        if t.hidden_dora:
            np.testing.assert_array_equal(row[HIDDEN_DORA], t.hidden_dora)


TRIAL_FIELDS = 47


def begin_trials(pool, actions):
    """Save just the root classification context, never individual trial histories."""
    pool.trials = wu_resident.zeros(pool, len(actions), 18)
    chosen = wu_resident.upload(pool, np.asarray(actions, dtype=np.int32))
    wu_resident.run(pool, "wu_trial_start", len(actions), chosen, pool.trials)


def trial_reply(pool, specs, actions, inputs):
    """Read the already computed public safety flags and shanten rows before play."""
    rows, safety = inputs[7], inputs[8]
    if (
        rows.size(-1) != 232
        or safety.shape[1:] != (14, 3)
        or specs.shape != (len(actions), 21)
    ):
        raise ValueError("invalid PRISM response layout")

    def array(t, dtype):
        t = torch.as_tensor(t).to(dtype).contiguous()
        return t if pool.cuda else t.cpu().numpy()

    wu_resident.run(
        pool,
        "wu_trial_reply",
        len(actions),
        array(specs, torch.int32),
        array(actions, torch.long),
        array(rows, torch.long),
        rows.size(1),
        array(safety, torch.uint8),
        pool.trials,
    )


def finish_trials(pool, slots):
    from . import wu_review

    out = torch.full(
        (len(slots), TRIAL_FIELDS), -1, dtype=torch.int16, device=slots.device
    )
    slots = slots.long().contiguous()
    wu_resident.run(
        pool,
        "wu_trial_finish",
        len(slots),
        slots if pool.cuda else slots.numpy(),
        pool.trials,
        out if pool.cuda else out.numpy(),
    )
    return wu_review.stage_report(out) if pool.cuda else (None, out)
