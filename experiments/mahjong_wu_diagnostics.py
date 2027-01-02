"""Detached WU metrics. Reduce fixed-size statistics once per PPO update."""

import torch

from vlm_rl.envs.mahjong import (
    discard_calls,
    dora_forecast,
    event_forecast,
    hand_forecast,
    rival_shape,
    score_forecast,
    wu_fast,
    wu_interaction,
    wu_link,
    wu_rollout,
)
from vlm_rl.envs.mahjong import opponents as op
from vlm_rl.envs.mahjong import wait_profiles as wp
from vlm_rl.envs.mahjong import yaku_distance as yd
from vlm_rl.envs.mahjong.constants import PAD_HAND


def hand_ranking(wait, ron, labels, no_safe):
    """One vote per decision/rival. Both heads are judged on legal ron labels."""
    yes, no = labels == 1, labels == 0
    valid = yes | no
    pairs = yes.unsqueeze(-1) & no.unsqueeze(-2)
    count = pairs.sum((-1, -2))
    compare = valid.sum(-1) >= 2
    measures = [count > 0, compare]
    for score in (wait, ron):
        gap = score.unsqueeze(-1) - score.unsqueeze(-2)
        correct = ((gap > 0) + (gap == 0) * 0.5) * pairs
        auc = correct.sum((-1, -2)) / count.clamp_min(1)
        best = score.masked_fill(~valid, torch.inf).amin(-1, keepdim=True)
        chosen = (score <= best + 1e-6) & valid
        exposure = (chosen & yes).sum(-1) / chosen.sum(-1).clamp_min(1)
        measures.extend((auc, exposure * compare))
    values = torch.stack(measures, -1)
    return torch.stack((values.sum((0, 1)), (values * no_safe[..., None]).sum((0, 1))))


def release_top(scores, released, linked):
    """Rival-by-rival top face, crediting ties uniformly even when no copy leaves."""
    held = (
        linked[:, :820].reshape(-1, 4, 205)[:, :3, op.COUNT_START : op.ROUTE_START] > 0
    )
    scores, released = scores[:, 1:], released[:, 1:]
    valid = released >= 0
    yes = released > 0
    totals = []
    for pool in (valid, valid & held):
        n = pool.sum(-1)
        usable = n >= 2
        best = scores.masked_fill(~pool, -torch.inf).amax(-1, keepdim=True)
        tied = pool & (scores == best)
        top = (tied & yes).sum(-1) / tied.sum(-1).clamp_min(1)
        random = (pool & yes).sum(-1) / n.clamp_min(1)
        totals.extend((usable.sum(), (top * usable).sum(), (random * usable).sum()))
    return torch.stack(totals)


class Predictions:
    BINS = 1024

    def __init__(self):
        self.counts = {}
        self.errors = {}
        self.amounts = {}
        self.defense = None
        self.ranking = None
        self.noten = None
        self.release = None

    def _record_noten(self, rows, selected, labels, valid, prob):
        """One observation per rival, conditional on the chosen action leaving us noten."""
        picked = rows[..., yd.PARENT] == selected[:, None] + 1
        known_noten = (rows[..., yd.KNOWN] > 0) & (rows[..., yd.SHANTEN] > 0)
        # When follow-ups remain unresolved, require every continuation to agree.
        noten = picked.any(1) & (~picked | known_noten).all(1)
        truth = labels[:, 1211:1217].reshape(-1, 2, 3).transpose(1, 2).float()
        keep = (valid & noten)[:, None, None] & (truth >= 0)
        fields = torch.stack(
            (torch.ones_like(prob), truth, prob, (prob - truth).square()), -1
        )
        totals = fields.masked_fill(~keep[..., None], 0).sum(1)
        if self.noten is None:
            self.noten = prob.new_zeros(len(op.Responses.ARMS), 2, 4)
        arm = labels[:, 1223].long().clamp_min(0)
        self.noten.scatter_add_(0, arm[:, None, None].expand_as(totals), totals)

    @staticmethod
    def _accumulate(store, keys, values):
        # Keep named views for the report, but launch a single vector addition.
        if all(k in store for k in keys):
            values = torch.stack([store[key] for key in keys]) + values
        elif any(k in store for k in keys):
            values = torch.stack(
                [store.get(k, 0) + v for k, v in zip(keys, values, strict=True)]
            )
        store.update(zip(keys, values.unbind(), strict=True))

    @torch.no_grad()
    def binary(self, key, p, y):
        self._binary_batch([key], p.reshape(1, -1), y.reshape(1, -1))

    def _binary_batch(self, keys, p, y, active=None):
        # [metric, observations]. Do not synchronize to select valid labels.
        p, y = p.float(), y.float()
        valid = (y == 0) | (y == 1)
        # Keep the 16 equal-width calibration buckets. Within the first,
        # use finer ranks near zero for rare hands (e.g. 0.01% vs 0.1%).
        x = p.nan_to_num().clamp(0, 1) * 16
        rank = torch.where(x < 1, x.sqrt().sqrt(), x)
        bin_id = (rank * (self.BINS // 16)).long().clamp_max(self.BINS - 1)
        index = bin_id + (y == 1).long() * self.BINS
        errors = torch.stack((p, (p - y).square(), ((p >= 0.5) == (y == 1)).float()), 1)
        if active is not None:
            valid = valid & active
        bins = p.new_zeros(*valid.shape[:-1], self.BINS * 2)
        bins.scatter_add_(-1, index.expand_as(valid), valid.float())
        self._accumulate(self.counts, keys, bins.reshape(len(keys), -1))
        totals = errors.masked_fill(~valid.unsqueeze(-2), 0).sum(-1)
        self._accumulate(self.errors, keys, totals.reshape(len(keys), 3))

    def _responses(self, arms, observed, events, amounts=()):
        # Compute each probability once. An arm is a grouping key, never an
        # extra observation. Pad own draws with two missing seats, not negatives.
        active = (
            (
                observed[None, :, None]
                == torch.arange(len(arms), device=observed.device)[:, None, None]
            )
            .expand(-1, -1, 3)
            .reshape(len(arms), 1, -1)
        )

        def grouped(tasks):
            keys = [f"response_{name}_{key}" for name in arms for key, _, _ in tasks]

            def pad(x, value):
                return (
                    x
                    if x.size(1) == 3
                    else torch.nn.functional.pad(x, (0, 2), value=value)
                )

            values = torch.stack([pad(x, 0) for _, x, _ in tasks])
            targets = torch.stack([pad(y, -1) for _, _, y in tasks])
            return keys, values.flatten(1), targets.flatten(1)

        self._binary_batch(*grouped(events), active)
        if amounts:
            keys, delta, target = grouped(amounts)
            keep = (target >= 0) & active
            clean = delta.masked_fill(~keep, 0)
            scores = torch.stack(
                (keep.float().sum(-1), clean.abs().sum(-1), clean.sum(-1)), -1
            )
            self._accumulate(self.errors, keys, scores.reshape(len(keys), 3))

    @torch.no_grad()
    def add(
        self,
        pred,
        linked,
        forecast,
        inputs,
        selected,
        river_reader=None,
        *,
        shape_labels=None,
    ):
        # Group by label width so a single kernel covers all yaku, for
        # example, without padding the small heads to the 34-face width.
        groups = {}

        def binary(key, p, y):
            groups.setdefault(p.numel(), []).append((key, p.flatten(), y.flatten()))

        self._collect(pred, linked, forecast, inputs, selected, river_reader, binary)
        interaction = getattr(pred[3], "interaction", None) if len(pred) > 3 else None
        if interaction is not None:
            z, y, p, t, released = wu_interaction.observed(
                interaction[:256], linked[:256]
            )
            closed = z[..., :3].softmax(-1)
            stance = p[..., :5].softmax(-1)

            def event(values, mask):
                return mask.short().masked_fill(values < 0, -1)

            binary(
                "interaction_riichi", closed[..., 1], event(y[..., 0], y[..., 0] == 1)
            )
            binary("interaction_dama", closed[..., 2], event(y[..., 0], y[..., 0] == 2))
            binary("interaction_draw", z[..., 3].sigmoid(), y[..., 1])
            top = release_top(z[..., wu_interaction.FIELDS :], released, linked[:256])
            self.release = top if self.release is None else self.release + top
            binary(
                "interaction_release",
                z[..., wu_interaction.FIELDS :].sigmoid(),
                released,
            )
            binary(
                "interaction_push",
                stance[..., :2].sum(-1),
                event(t[..., 0], t[..., 0] <= 1),
            )
            binary("interaction_fold", stance[..., 2], event(t[..., 0], t[..., 0] == 2))
            for name, i, j in (
                ("switch", 5, 1),
                ("hit", 6, 2),
                ("reversal", 8, 4),
                ("call", 9, 5),
            ):
                binary("interaction_" + name, p[..., i].sigmoid(), t[..., j])
        if shape_labels is not None:
            scores = pred[0][:256, :, op.SHAPE]
            distance, improve, wait = rival_shape.distributions(scores)
            for key, p, target, index in (
                ("noten_one", distance, shape_labels[0], 0),
                ("noten_two_or_less", distance, shape_labels[0], 1),
                ("noten_upto_8", improve, shape_labels[1], 1),
                ("ready_upto_2", wait, shape_labels[2], 1),
                ("ready_upto_4", wait, shape_labels[2], 2),
            ):
                y = target[:256]
                binary(
                    key,
                    p[..., : index + 1].sum(-1),
                    (y <= index).long().masked_fill(y < 0, -1),
                )
        for group in groups.values():
            keys, probs, labels = zip(*group)
            self._binary_batch(keys, torch.stack(probs), torch.stack(labels))

    @torch.no_grad()
    def waits(self, shape, whole, position, river, codes, targets):
        """Three other seats, given real tenpai. Match the head's training stages."""
        active = targets[..., 0] == 1
        if whole is not None:
            active = active & wp.wait_onset(targets[..., op.STAGE])
        mask = (codes > 0) & active[..., None]
        truth = wp.unpack((codes | river).masked_fill(~mask, 0), torch.int8)
        seat = truth.amax(-2)
        valid = mask.any(-1)

        def measure(prefix, names, prob, actual, keep):
            self._binary_batch(
                [prefix + name for name in names],
                prob.flatten(0, -2).T,
                actual.masked_fill(~keep[..., None], -1).flatten(0, -2).T,
            )

        measure(
            "wait_face_",
            wp.SHAPES,
            wp.shape_probabilities(shape.float()),
            truth[..., : wp.S],
            mask,
        )
        if whole is not None:
            measure(
                "wait_whole_",
                wp.SHAPES,
                whole.float().sigmoid(),
                seat[..., : wp.S],
                valid,
            )
        possible = wp.unpack(river, torch.bool)[..., wp.S :].any(-2)
        measure(
            "wait_pos_",
            wp.POSITIONS,
            position.float().sigmoid() * possible,
            seat[..., wp.S :],
            valid,
        )

    def _amount(self, key, p, y, valid):
        delta = p - y
        values = torch.stack(
            (torch.ones_like(p), p, y.float(), delta.abs(), delta.square()), -1
        )
        sums = values.masked_fill(~valid[..., None], 0).reshape(-1, 5).sum(0)
        self.amounts[key] = self.amounts.get(key, 0) + sums

    def _collect(self, pred, linked, forecast, inputs, selected, river_reader, binary):
        # One sample from every eighth shuffled microbatch, before that
        # minibatch's gradient step. Never feed metrics back to either head.
        y = linked[:256, :820].reshape(-1, 4, 205)
        # Public safety against every current riichi. Count a choice only
        # when at least one safe and one unconfirmed discard were legal.
        state, tokens, choices = (v[:256] for v in inputs[:3])
        faces = (tokens[:, :14, 1].long() - 1) % 34
        declared = state[:, 5:8] > 0
        safe = ((y[:, :3, op.SAFE] > 0) | ~declared[..., None]).all(1)
        slots = (choices[..., 2].long() - 1).clamp(0, 13)
        known = safe.gather(1, faces.gather(1, slots))
        legal = choices[..., 0] == 1
        under = declared.any(1) & legal.any(1) & (state[:, 4] == 0) & (y[:, 0, 0] >= 0)
        available = (known & legal).any(1)
        choice = under & available & (~known & legal).any(1)
        took = known.gather(1, selected[:256, None]).squeeze(1)
        counts = torch.stack(
            [under, under & ~available, choice, choice & took, choice & ~took]
        ).sum(1)
        self.defense = counts if self.defense is None else self.defense + counts
        z = pred[0][:256].float()
        p = z.sigmoid()
        binary("tenpai", p[..., 0], y[:, :3, 0])
        response = getattr(pred[3], "response_logits", None) if len(pred) > 3 else None
        if response is not None and linked.size(1) >= 1228:
            labels = linked[:256]
            raw = op.Responses.observed(response[:256], labels)
            ready = raw[..., 5:8].softmax(-1)
            closed = labels[:, 1207:1210]

            def style(logits, target):
                probs = logits.softmax(-1)
                return (
                    (
                        "push",
                        probs[..., :2].sum(-1),
                        (target < 2).long().masked_fill(target < 0, -1),
                    ),
                    (
                        "fold",
                        probs[..., 2],
                        (target == 2).long().masked_fill(target < 0, -1),
                    ),
                )

            public = (
                *style(raw[..., :5], labels[:, 1204:1207]),
                (
                    "riichi",
                    ready[..., 1],
                    (closed == 1).long().masked_fill(closed < 0, -1),
                ),
                (
                    "dama",
                    ready[..., 2],
                    (closed == 2).long().masked_fill(closed < 0, -1),
                ),
            )
            self._responses(("quiet", "pressure"), labels[:, 1210], public)

            current, valid = op.Responses.observed_personal(
                pred[3].matchup_logits[:256], pred[3].call_ids[:256], labels
            )
            paid = labels[:, 1217:1220].float()
            error = torch.nn.functional.softplus(current[..., 2]) * 8000 - paid * 100
            up, down = op.Responses.reversals(labels)
            later = current[..., :2].sigmoid()
            self._record_noten(inputs[7][:256], selected[:256], labels, valid, later)
            events = (
                *style(current[..., 3:8], labels[:, 1220:1223]),
                ("later_hit", later[..., 0], labels[:, 1211:1214]),
                ("later_ron", later[..., 1], labels[:, 1214:1217]),
                ("ron_overtake", current[..., 8].sigmoid(), up),
                ("hit_overtaken", current[..., 9].sigmoid(), down),
            )
            amounts = ()
            if current.size(-1) > 10 and labels.size(1) >= 1251:
                extra, amounts = op.Responses.outcome_targets(current, labels)
                reply = current[..., 17:20].softmax(-1)
                events += tuple((key, score.sigmoid(), y) for key, score, y in extra)
                events += tuple(
                    (
                        key,
                        reply[..., i],
                        (closed == i).long().masked_fill(closed < 0, -1),
                    )
                    for i, key in ((1, "riichi"), (2, "dama"))
                )
                amounts = tuple(
                    (key, torch.nn.functional.softplus(score) * 8000 - y * 100, y)
                    for key, score, y in amounts
                )
            self._responses(
                op.Responses.ARMS,
                labels[:, 1223].masked_fill(~valid, -1),
                events,
                (("points", error, paid), *amounts),
            )
        binary("tenpai_quiet", p[..., 0], y[:, :3, 0].masked_fill(declared, -1))
        sl = slice(1, 35)
        waits = y[:, :3, sl]
        if len(pred) > 3 and getattr(pred[3], "shape_logits", None) is not None:
            profile = pred[3]
            self.waits(
                profile.shape_logits[:256, 1:],
                profile.whole_logits[:256, 1:]
                if profile.whole_logits is not None
                else None,
                profile.position_logits[:256, 1:],
                profile.river_codes[:256, 1:],
                linked[:256, 824:960].reshape(-1, 4, 34)[:, 1:],
                y[:, :3],
            )
        unknown = y[:, :3, op.SAFE] == 0
        binary("wait", p[..., sl], waits.masked_fill(~unknown, -1))
        binary(
            "wait_ready",
            p[..., sl],
            waits.masked_fill(~unknown | (y[:, :3, :1] != 1), -1),
        )
        binary(
            "wait_quiet",
            p[..., sl],
            waits.masked_fill(~unknown | declared[..., None] | (y[:, :3, :1] != 1), -1),
        )
        if river_reader is not None:
            keys = event_forecast.neighbors(tokens[:, PAD_HAND:].long(), river_reader)
            for distance, offsets in ((1, keys[..., 1:3]), (2, keys[..., ::3])):
                seen = keys.new_zeros(len(keys), 4 * 34 + 1)
                seen.scatter_(1, offsets.flatten(1), 1)
                near = seen[:, 34:-1].view(-1, 3, 34).bool()
                valid = near & unknown & (y[:, :3, :1] == 1)
                binary(
                    f"river_near_{distance}", p[..., sl], waits.masked_fill(~valid, -1)
                )
        sl = slice(35, op.SCORE_START)
        slots = faces[:, None].expand(-1, 3, -1)
        eligible = unknown.gather(2, slots) & (y[:, :3, :1] == 1)
        ranked = hand_ranking(
            p[..., 1:35].gather(2, slots),
            p[..., sl],
            y[:, :3, sl].masked_fill(~eligible, -1),
            (under & ~available)[:, None] & declared,
        )
        self.ranking = ranked if self.ranking is None else self.ranking + ranked
        binary("ron", p[..., sl], y[:, :3, sl])
        for key, selected_seat in (("ron_quiet", ~declared), ("ron_riichi", declared)):
            binary(
                key,
                p[..., sl],
                y[:, :3, sl].masked_fill(~eligible | ~selected_seat[..., None], -1),
            )
        binary("ron_ready", p[..., sl], y[:, :3, sl].masked_fill(y[:, :3, :1] != 1, -1))
        binary("public_self_ready", pred[1][:256, 0, 0].float().sigmoid(), y[:, 3, 0])
        binary(
            "public_self_wait",
            pred[1][:256, 0, 1:35].float().sigmoid(),
            y[:, 3, 1:35].masked_fill(y[:, 3, op.SAFE] != 0, -1),
        )
        distribution = pred[2][:256, 1:].float().softmax(-1)
        held = y[:, :3, op.COUNT_START : op.ROUTE_START]
        binary("held", 1 - distribution[..., 0], held.clamp_max(1))
        expected_counts = dora_forecast.expected_counts(distribution)
        self._amount("held_count", expected_counts, held, held >= 0)
        dora = getattr(pred[3], "dora", None) if len(pred) > 3 else None
        if dora is not None:
            raw = dora[:256]
            codes = wu_link.dora_targets(linked[:256])
            bonus, red = dora_forecast.estimates(raw)
            actual, reds = dora_forecast.labels(codes)
            valid = (codes[:, 1:] >= 0) & (y[:, :3, 0] >= 0)
            baseline = dora_forecast.from_expected(
                expected_counts, tokens[:, PAD_HAND:]
            )
            self._amount("rival_hidden_dora", bonus[:, 1:], actual[:, 1:], valid)
            self._amount("rival_count_dora", baseline, actual[:, 1:], valid)
            self._amount(
                "rival_hidden_red",
                red[:, 1:].sum(-1),
                reds[:, 1:].sum(-1),
                valid & (codes[:, 1:] < 256),
            )
            unseen = dora_forecast.red_valid(raw, codes)
            for i, suit in enumerate("mps"):
                keep = valid & unseen[:, i, None]
                binary(
                    "rival_red_" + suit,
                    red[:, 1:, i],
                    reds[:, 1:, i].masked_fill(~keep, -1),
                )
        for j in range(3):
            binary(
                f"ready_in_{j + 1}",
                p[..., op.CALL_START + 2 * j + 1],
                y[:, :3, op.TURNS.start + j],
            )
        calls = discard_calls.probabilities(z[..., -discard_calls.SIZE :])
        truth = discard_calls.joint_scores(y[:, :3, -discard_calls.SIZE :])[..., 1:]
        binary("called", calls.sum(-1), truth.amax(-1))
        # Only the actual discard is observed. Sum mutually exclusive seats,
        # and keep unknown actions at -1 rather than treating them as passes.
        for j, kind in enumerate(discard_calls.CALLS):
            binary(
                "called_" + kind,
                calls[..., j::3].sum(-1),
                truth[..., j::3].amax(-1),
            )
        if forecast is None:
            return
        rivals = forecast.players
        observed = linked[:256, 1199] == 1
        if rivals.later_calls is not None:
            # A future opportunity is a different trial from an immediate
            # call. Count only faces actually discarded later in this hand.
            later = linked[:256, 966:1102].reshape(-1, 4, 34)
            active = forecast.active[:256].gather(1, selected[:256, None])
            valid = (later[:, :1] == 1) & (active & observed[:, None])[..., None]
            binary(
                "later_calls",
                rivals.later_calls[:256].float().sigmoid(),
                later[:, 1:].masked_fill(~valid, -1),
            )
        if rivals.tsumo_logits is not None:
            target = linked[:256, 1103:1112].reshape(-1, 3, 3)
            target = target.masked_fill(~observed[:, None, None], -1)
            prob = rivals.tsumo_logits[:256].float().sigmoid()
            for j, key in enumerate(("tsumo", "tsumo_overtaken", "tsumo_rank_drop")):
                binary(key, prob[..., j], target[..., j])
            # Ron rank changes are conditional on a legal ron at that slot.
            for j, key in enumerate(("ron_overtaken", "ron_rank_drop")):
                binary(
                    key,
                    p[..., op.RISK_COLUMNS][..., j::2],
                    y[:, :3, op.RISK_COLUMNS][..., j::2],
                )
        if rivals.yaku_logits is not None:
            outcomes = (
                linked[:256, 1112:1145]
                .reshape(-1, 3, 11)
                .masked_fill(~observed[:, None, None], -1)
            )
            probs = rivals.yaku_logits[:256].float().sigmoid()
            for j, name in enumerate(("win", *hand_forecast.GOALS)[: probs.size(-1)]):
                target = outcomes[..., j]
                if j and rivals.yaku_mask is not None:
                    target = target.masked_fill(~rivals.yaku_mask[:256, ..., j], -1)
                if (
                    name == "yakuhai"
                    and rivals.meld is not None
                    and rivals.meld.flush is not None
                ):
                    target = target.masked_fill(
                        rivals.meld.allowed[:256, 1:, :, 1].any(-1), -1
                    )
                binary("rival_" + name, probs[..., j], target)
        if rivals.meld is not None and linked.size(1) >= event_forecast.LABELS.stop:
            meld = event_forecast.MeldPrediction(
                *(None if x is None else x[:256] for x in rivals.meld)
            )
            codes = linked[:256, event_forecast.LABELS].masked_fill(
                ~observed[:, None], -1
            )
            ordinary, family, pattern = meld.targets(codes)
            probs = meld.inputs()
            if meld.concealed is not None:
                kinds = wu_link.concealed_targets(linked[:256])[:, 1:].masked_fill(
                    ~observed[:, None], -1
                )
                for key, p, yes, valid in meld.concealed_metrics(kinds):
                    binary("rival_" + key, p, yes.long().masked_fill(~valid, -1))
            if meld.outside is not None:
                kind = event_forecast.outside_targets(codes[:, 1:])
                outside = meld.outside_probs()[:, 1:]
                valid = (kind >= 0) & (meld.outside[:, 1:, 0] != -1e4)
                for i, key in enumerate(("outside", *event_forecast.OUTSIDE)):
                    yes = kind == i if i else kind > 0
                    binary(
                        "rival_" + key,
                        outside[..., i],
                        yes.long().masked_fill(~valid, -1),
                    )
            if meld.flush is not None:
                either, pure, suit = event_forecast.flush_targets(codes[:, 1:])
                p_any, p_pure, p_suit = meld.flush_probs()
                logits = meld.flush[:, 1:]
                binary(
                    "rival_flush",
                    p_any[:, 1:, 0],
                    either.masked_fill(logits[..., 0] == -1e4, -1),
                )
                binary(
                    "rival_pure_given_flush",
                    p_pure[:, 1:, 0],
                    pure.masked_fill(logits[..., 1] == -1e4, -1),
                )
                unknown = (logits[..., 2:] != -1e4).all(-1)
                for k, key in enumerate(("man", "pin", "sou")):
                    binary(
                        "rival_flush_" + key,
                        p_suit[:, 1:, k],
                        (suit == k).long().masked_fill((suit < 0) | ~unknown, -1),
                    )
                for j, key in enumerate(("sangen", "suushi")):
                    label = family[:, 1:, j]
                    raw = meld.honors[:, 1:, j]
                    binary(
                        "rival_" + key,
                        raw[..., 0].sigmoid(),
                        (label > 0)
                        .long()
                        .masked_fill((label < 0) | (raw[..., 0].abs() == 1e4), -1),
                    )
                    binary(
                        "rival_big_given_" + key,
                        raw[..., 1].sigmoid(),
                        (label == 2)
                        .long()
                        .masked_fill((label <= 0) | (raw[..., 1].abs() == 1e4), -1),
                    )
            for j, goal in enumerate(event_forecast.MELD_GOALS):
                if meld.flush is not None and goal == 1:
                    continue
                name = hand_forecast.SINGLE_GOALS[goal]
                binary(
                    "meld_" + name, probs.members[:, 1:, :, j], ordinary[:, 1:, :, j]
                )
            # One record per winning seat, regardless of how many calls it made.
            for j, name in enumerate(event_forecast.FAMILIES):
                if j < 4:
                    target = family[:, 1:, j // 2]
                    positive = target == 1 + j % 2
                else:
                    target = pattern[:, 1:]
                    lo, hi = ((1, 8), (8, 17), (17, 20))[j - 4]
                    positive = (target >= lo) & (target < hi)
                binary(
                    "rival_" + name,
                    probs.seats[:, 1:, j],
                    positive.long().masked_fill(target < 0, -1),
                )
        if rivals.scores is not None:
            prices = linked[:256, 1145:1196].reshape(-1, 3, 17).float()
            han = prices[..., 0]
            if dora is not None:
                win_bonus = dora_forecast.winning(rivals.scores)[:256]
                for i, k in enumerate(("rival_win_dora", "rival_win_red")):
                    self._amount(
                        k,
                        win_bonus[..., i],
                        prices[..., 3 + dora_forecast.WIN_GROUPS[i]],
                        observed[:, None] & (han > 0),
                    )
            # Pinfu contributes exactly one han. The existing contribution
            # head therefore already has a binary pinfu target on winners.
            pinfu = score_forecast.GROUPS.index((7,))
            binary(
                "rival_pinfu",
                rivals.scores.contribution[:256, ..., pinfu].float().sigmoid(),
                prices[..., 3 + pinfu]
                .long()
                .masked_fill(~observed[:, None] | (han <= 0), -1),
            )
            binary(
                "rival_yakuman",
                rivals.scores.han[:256].float().softmax(-1)[..., -1],
                (han == 13).long().masked_fill(~observed[:, None] | (han <= 0), -1),
            )
            amounts = prices[..., 2] * 100
            logits = rivals.scores.points[:256].float()
            expected = logits.softmax(-1) @ wu_fast.constant(
                logits, score_forecast.POINTS
            )
            valid = (amounts > 0) & observed[:, None]
            self.errors["win_points"] = self.errors.get("win_points", 0) + torch.stack(
                [
                    valid.float().sum(),
                    (expected - amounts).abs().masked_fill(~valid, 0).sum(),
                    (expected - amounts).masked_fill(~valid, 0).sum(),
                ]
            )

    def report(self, world=1):
        if not self.counts:
            return {}
        # Local shape buckets can differ across ranks. Reduce in name order.
        names, errors = sorted(self.counts), sorted(self.errors)
        fields = [self.counts[k] for k in names] + [self.errors[k] for k in errors]
        if self.ranking is not None:
            fields.append(self.ranking.flatten())
        if self.noten is not None:
            fields.append(self.noten.flatten())
        if self.release is not None:
            fields.append(self.release)
        amounts = sorted(self.amounts)
        fields.extend(self.amounts[k] for k in amounts)
        joined = torch.cat(fields)
        if world > 1:
            torch.distributed.all_reduce(joined)
        x = joined.cpu().double()
        result = {}
        if amounts:
            end = -5 * len(amounts)
            for key, (n, p, y, absolute, square) in zip(
                amounts, x[end:].reshape(-1, 5).tolist(), strict=True
            ):
                result[key] = {
                    "n": int(n),
                    "mean_p": p / n if n else None,
                    "mean_y": y / n if n else None,
                    "mae": absolute / n if n else None,
                    "rmse": (square / n) ** 0.5 if n else None,
                }
            x = x[:end]
        if self.release is not None:
            for pool, (n, top, random) in zip(
                ("all", "held"), x[-6:].reshape(2, 3).tolist(), strict=True
            ):
                if n:
                    result[f"interaction_top_{pool}"] = {
                        "n": int(n),
                        "top": top / n,
                        "uniform": random / n,
                    }
            x = x[:-6]
        if self.noten is not None:
            size = self.noten.numel()
            totals = x[-size:].view_as(self.noten).tolist()
            x = x[:-size]
            for arm, stats in zip(op.Responses.ARMS, totals, strict=True):
                for key, (n, yes, mass, error) in zip(
                    ("later_hit", "later_ron"), stats, strict=True
                ):
                    result[f"response_{arm}_noten_{key}"] = {
                        "n": int(n),
                        "positive": int(yes),
                        "mean_p": mass / n if n else None,
                        "brier": error / n if n else None,
                    }
        if self.ranking is not None:
            n_stats = self.ranking.numel()
            totals = x[-n_stats:].view_as(self.ranking).tolist()
            x = x[:-n_stats]
            for key, (n, m, wait, wait_min, ron, ron_min) in zip(
                ("hand_ron", "no_safe_riichi"), totals, strict=True
            ):
                result[key] = {
                    "n": int(n),
                    "decisions": int(m),
                    "wait_auc": wait / n if n else None,
                    "ron_auc": ron / n if n else None,
                    "wait_min": wait_min / m if m else None,
                    "ron_min": ron_min / m if m else None,
                }
        bins = x[: len(self.counts) * 2 * self.BINS].reshape(-1, 2, self.BINS)
        values = x[len(self.counts) * 2 * self.BINS :].reshape(-1, 3).tolist()
        scores = dict(zip(errors, values, strict=True))
        for key, (neg, pos) in zip(names, bins, strict=True):
            mass, error, correct = scores[key]
            yes, no = pos.sum().item(), neg.sum().item()
            n = yes + no
            auc = (
                (pos * (neg.cumsum(0) - neg / 2)).sum().item() / (yes * no)
                if yes and no
                else None
            )
            result[key] = {
                "n": int(n),
                "positive": int(yes),
                "auc": auc,
                "mean_p": mass / n if n else None,
                "brier": error / n if n else None,
                "accuracy": correct / n if n else None,
                "histogram": [
                    v.reshape(16, -1).sum(1).int().tolist() for v in (neg, pos)
                ],
            }
        for key in sorted(scores.keys() - self.counts.keys()):
            n, mae, bias = scores[key]
            result[key] = {
                "n": int(n),
                "mae": mae / n if n else None,
                "bias": bias / n if n else None,
            }
        if self.defense is not None:
            if world > 1:
                torch.distributed.all_reduce(self.defense)
            result["vs_riichi"] = dict(
                zip(
                    ("discards", "no_safe", "choice", "safe", "unconfirmed"),
                    self.defense.tolist(),
                    strict=True,
                )
            )
        return result


class ReviewBatch:
    """Freeze policy outputs. The rollout bank stays immutable through review."""

    def __init__(self, inputs, probs, q_all, *, observations=None):
        choices = inputs[2]
        # Preserve the two-stage arena decision independently of the joint
        # argmax used by historical Q and first-pair reports.
        self.declare = (choices[..., 0] == 1) & (choices[..., 1] == 1)
        self.arena_before = self.arena_pick(probs)
        self.actions = torch.cat(
            (probs[..., None], q_all.float(), choices[..., :6].float()), -1
        ).cpu()
        self.device = probs.device
        if observations and isinstance(observations[0], wu_rollout.Row):
            self.rows = observations
        else:
            self.rows = None
            self.context = self.snapshot(inputs)

    def arena_pick(self, probs):
        """WU equivalent of choose_greedy. Ties favor the ordinary discard."""
        p = probs.double()
        choose = p.masked_fill(~self.declare, 0).sum(1) > p.masked_fill(
            self.declare, 0
        ).sum(1)
        return probs.masked_fill(self.declare != choose[:, None], -1).argmax(1)

    @staticmethod
    def snapshot(inputs):
        state, tiles = inputs[:2]
        return tiles[:, :14, 1].cpu(), state[:, :20].cpu(), tiles[:, 14:, :9].cpu()

    def detail(self, i, preferred, *, snapshot=None):
        hand, state, public = (
            snapshot if snapshot is not None else (t[i] for t in self.context)
        )
        return {
            "hand": hand.tolist(),
            "state": state.tolist(),
            "public": [t for t in public.tolist() if t[0]],
            "actions_p_q_tiles": [
                [a, *v]
                for a, v in enumerate(self.actions[i].tolist())
                if v[0] > 0 or a == preferred
            ],
        }


def review_sample(rows, seed, batches=()):
    from random import Random

    rng = Random(seed)
    chosen = []
    for test in (lambda r: r.get("q_disagrees"), lambda r: r["review"], lambda r: True):
        group = [i for i, r in enumerate(rows) if test(r) and i not in chosen]
        chosen.extend(rng.sample(group, min(4, len(group))))
    if batches:
        # Rows stay in rollout order in both passes. The last batch can be short.
        width = len(batches[0].actions)
        deferred = []
        for i in chosen:
            batch, local = divmod(i, width)
            source = batches[batch]
            if source.rows is None:
                rows[i].update(source.detail(local, rows[i]["q_top"]))
            else:
                deferred.append((source, local, rows[i]))
        if deferred:
            # At most twelve rows, even when PRISM compared thousands of roots.
            selected = [source.rows[j] for source, j, _ in deferred]
            inputs = wu_rollout.gather(selected, deferred[0][0].device)
            context = ReviewBatch.snapshot(inputs)
            for (source, j, row), values in zip(deferred, zip(*context), strict=True):
                row.update(source.detail(j, row["q_top"], snapshot=values))
    return [rows[i] for i in sorted(chosen)]


def q_outcomes(stats, record, pair):
    """Compare actor and Q only on actions for which PRISM observed a return."""
    if pair.audit is None:
        return
    record.update(pair.audit)
    gaps = {pair.played: 0.0, **{c.alternative: float(c.gap) for c in pair.contrasts()}}
    record["realized"] = list(gaps.items())
    actor, q = record["before"], record["q_top"]
    record["q_disagrees"] = actor != q
    for prefix in ("decision_q.", f"decision_q.{pair.kind}."):
        stats[prefix + "roots"] += 1
        if actor == q:
            continue
        stats[prefix + "disagree"] += 1
        if actor not in gaps or q not in gaps:
            continue
        margin = gaps[q] - gaps[actor]
        stats[prefix + "measured"] += 1
        stats[prefix + "margin_sum"] += margin
        stats[
            prefix
            + ("q_better" if margin > 0 else "actor_better" if margin < 0 else "tie")
        ] += 1
