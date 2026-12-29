"""Link the greedy WU preview to its parent without reading the actor on host.

The native reply and quote banks already contain every continuation. Build
the fixed routing and reserve enough room for the longest legal quote set
*before* running the preview. No preview decision is a PPO transition.
"""

import numpy as np
import torch

from . import latency
from .preview_reuse import Batch
from .wu_discard import REPLY
from .wu_quotes import PRICE
from .wu_transfer import _transfer


def _rows(raw, host):
    return raw if raw is not None else torch.from_numpy(host)


class Plan:
    def __init__(self, views, jobs, packet, device):
        declarations, replies, priced = [], [], []
        self.template = []
        self.lanes = set()
        prices = packet.pricing
        for j, (b, action, post, encoded) in enumerate(jobs):
            self.lanes.add(b)
            c = encoded.choices
            legal = np.flatnonzero((c[:, 0] == 1) & (c[:, 1] != 1))
            if action is None:
                # Both sets share one public view, but have different masks.
                reach = np.flatnonzero((c[:, 0] == 1) & (c[:, 1] == 1))
                slots = int(np.count_nonzero(c[:, 1] == 1))
                declarations.append((b, j, slots, len(encoded.choice_draws)))
                self.template.append((legal[0], reach[0], 0))
                continue
            key = id(views[b])
            ids = np.zeros(14, np.int64)
            if key in prices.mapping:
                variants = prices.mapping[key][action]
                for k in legal:
                    ids[k] = variants[post.choices[k].tiles[0]]
                # This upper bound is independent of the actor's scores.
                first = legal[prices.host[ids[legal], 684].argmax()]
                priced.append((b, action, j, *ids))
            else:
                variants = packet.selection[key]
                for k in legal:
                    ids[k] = variants[action, post.choices[k].tiles[0]]
                first = legal[0]
                replies.append((b, action, j, *ids))
            self.template.append((first, 0, 0))
        self.priced_lanes = list(dict.fromkeys(row[0] for row in priced))
        self.indices = tuple(
            np.asarray(x, dtype=np.int64) for x in (declarations, replies, priced)
        )
        self.device = device
        if replies:
            self.replies = _rows(packet.device, packet.raw)[packet.offset :].view(
                -1, REPLY
            )
        if priced:
            self.quotes = _rows(prices.device, prices.host)

    def prepare(self, rows):
        arrays = []
        for group in self.indices:
            if not len(group):
                continue
            if group.shape[1] == 4:
                arrays.append(group)
                continue
            # The preview chooses a physical option. Each unmasked parent
            # contributes exactly one draw plan, including the pass option.
            slot = np.array(
                [np.count_nonzero(rows[b].choices[:a, 0]) for b, a in group[:, :2]],
                np.int64,
            )
            arrays.append(np.column_stack((group, slot)))
        if self.priced_lanes:
            cap = max(len(rows[b].choice_draws) for b in self.priced_lanes)
            sizes = np.zeros((len(self.priced_lanes), cap), np.int64)
            for i, b in enumerate(self.priced_lanes):
                ends = rows[b].choice_draws[:, 0]
                sizes[i, : len(ends)] = np.diff(ends, prepend=0)
            arrays.extend((np.asarray(self.priced_lanes, np.int64), sizes))
        tables = iter(_transfer(arrays, self.device))
        self.declarations, self.simple, self.priced = (
            next(tables) if len(group) else None for group in self.indices
        )
        if self.priced_lanes:
            self.groups, self.sizes = tables

    @staticmethod
    def pick(inputs, selected, routing):
        b, a, j, slot = routing[:, 0], routing[:, 1], routing[:, 2], routing[:, -1]
        chosen = selected.index_select(0, j)
        inputs[15][b, a, 1 : chosen.size(1) - 1] = chosen[:, 2:]
        inputs[15][b, a, 13:] *= (a > 0)[:, None]
        ids = routing.gather(1, chosen[:, :1].long() + 3).flatten()
        return b, a, slot, ids

    def apply(self, inputs, selected):
        if self.declarations is not None:
            b, j, special, decline = self.declarations.unbind(1)
            pair = selected.index_select(0, j)[:, :2].long()
            inputs[19][b] = pair + 1
            inputs[16][b, special] = pair[:, 0] + 1
            order = (inputs[2][b, :, 0] != 0).long().cumsum(1)
            pos = order.gather(1, pair[:, :1]).flatten() - 1
            inputs[17][b, decline] = inputs[17][b, pos]
        if self.simple is not None:
            b, a, slot, ids = self.pick(inputs, selected, self.simple)
            x = self.replies.index_select(0, ids)
            inputs[7][b, slot] = x[:, :232].long()
            inputs[17][b, slot] = x[:, 233:369].reshape(-1, 34, 4)
            inputs[9][b, a, -16:] = x[:, 369:].float()
        if self.priced is not None:
            self.expand(inputs, selected)

    def expand(self, inputs, selected):
        # Repack variable numbers of ron/tsumo rows without nonzero(), item()
        # or a host read of the selected wait count. Zero pad unused capacity.
        b, a, slot, ids = self.pick(inputs, selected, self.priced)
        x = self.quotes.index_select(0, ids)
        inputs[17][b, slot] = x[:, 378:514].reshape(-1, 34, 4)
        inputs[9][b, a] = x[:, :66].contiguous().view(torch.float32)
        masks = x[:, 650:684]
        while masks.shape[1] > 1:
            half = (masks.shape[1] + 1) // 2
            masks = masks[:, :half] | masks[:, -half:]
        inputs[12][b, a] = masks[:, 0]
        # Unchanged pass, ron, kan and win rows in a priced lane can move
        # when a preceding action has a shorter quote list.
        lanes = self.groups
        sizes = self.sizes
        group = (b[:, None] == lanes).long().argmax(1)
        parent = group * sizes.size(1) + slot
        begin = sizes.cumsum(1) - sizes
        base = inputs[7].index_select(0, lanes)
        extra = inputs[20].index_select(0, lanes)
        which = begin.new_zeros((sizes.numel(),))
        which[parent] = 1 + torch.arange(len(b), device=b.device)
        counts = x[:, 684].long()
        sizes[group, slot] = counts.clamp_min(1)
        ends = sizes.cumsum(1)
        columns = torch.arange(base.size(1), device=b.device).expand(len(lanes), -1)
        valid = columns < ends[:, -1:]
        plan = torch.searchsorted(ends, columns.contiguous(), right=True).clamp_max(
            sizes.size(1) - 1
        )
        offset = columns - (ends - sizes).gather(1, plan)
        old = (begin.gather(1, plan) + offset).clamp(0, base.size(1) - 1)
        row = torch.arange(len(lanes), device=b.device)[:, None]
        original = base[row, old]
        previous = extra[row, old]
        job = which.view_as(sizes).gather(1, plan) - 1
        idx = job.clamp_min(0)
        outcomes = x[:, 146:378][idx].long()
        price = x[:, 686:].reshape(len(x), 74, PRICE)[idx, offset.clamp(0, 73)]
        scored = (counts[idx] > 0)[..., None]
        outcomes[..., 2:4] = torch.where(scored, price[..., :2], outcomes[..., 2:4])
        outcomes[..., 22:26] = torch.where(
            scored, price[..., 2:6], outcomes[..., 22:26]
        )
        bits = torch.arange(55, device=b.device)
        yaku = (price[..., 6 + bits // 16] >> (bits % 16)) & 1
        outcomes[..., 26:81] = torch.where(scored, yaku, outcomes[..., 26:81])
        ippatsu = torch.where(scored, price[..., 10:12], 0)
        for target, new, oldrows in (
            (inputs[7], outcomes, original),
            (inputs[20], ippatsu, previous),
        ):
            values = torch.where((job >= 0)[..., None], new, oldrows)
            target.index_copy_(0, lanes, values.masked_fill_(~valid[..., None], 0))


class Archive:
    """Only the ordinary transition report needs a Python observation."""

    def __init__(self, batch, selection, finish, lanes):
        self.batch = batch
        self.selection = selection
        self.finish = finish
        self.lanes = lanes
        self.capture = None

    def restore(self, host, dispatch):
        from dataclasses import replace

        rows = self.finish(
            ((int(a), int(b), risk) for a, b, *risk in host.tolist()), self.batch
        )
        for i in self.lanes:
            old = self.batch[i]
            row = rows[i]
            # Input narrowing can run before infer. Preserve the exact dtypes.
            row = replace(row, tokens=old.tokens, choices=old.choices)
            self.batch[i] = row
            if self.capture is not None and id(old) in self.capture.lookup:
                self.capture.lookup[id(row)] = self.capture.lookup.pop(id(old))
            if dispatch.timeline is not None and id(old) in dispatch.timeline.index:
                index = dispatch.timeline.index
                index[id(row)] = index.pop(id(old))


@torch.no_grad()
def link(model, views, previews, jobs, finish, pack, packet, dispatch, check):
    plan = Plan(views, jobs, packet, model.state.weight.device)
    draft = finish(plan.template)
    plan.prepare(draft)
    inputs = model._inputs(pack(draft))
    selection = model.preview_tensor(previews)
    plan.apply(inputs, selection)
    timer = latency.current()
    if timer and timer.phase:
        timer.native["linked_previews"] += len(jobs)
        timer.native["linked_priced"] += len(plan.indices[2])
    batch = Batch(draft, previews.links, previews.predictions)
    archive = Archive(batch, selection, finish, plan.lanes)
    if check:
        archive.restore(selection.cpu(), dispatch)
        reference = model._inputs(list(batch), fused_upload=False)
        for i, (got, expected) in enumerate(zip(inputs, reference, strict=True)):
            if i in (7, 20) and got.size(1) > expected.size(1):
                torch.testing.assert_close(
                    got[:, expected.size(1) :],
                    torch.zeros_like(got[:, expected.size(1) :]),
                )
                got = got[:, : expected.size(1)]
            torch.testing.assert_close(
                got,
                expected,
                rtol=0,
                atol=0,
                msg=lambda m, i=i: f"WU linked field {i} {m}",
            )
        return batch
    else:
        dispatch.preview = archive
    batch.linked_inputs = inputs
    return batch
