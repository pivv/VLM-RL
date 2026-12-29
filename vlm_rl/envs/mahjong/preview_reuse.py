"""WU inference only. Share observers between a preview and its parent decision.

A link is (parent row, preview row, same discard options). Only batches own
links and predictions. Individual Encoded rows go to PPO and replay unchanged.
"""

from weakref import ref

import torch
from torch.nn import functional as F


class Predictions:
    def __init__(self, owner, size):
        self.owner = ref(owner)
        self.size = size
        self.opponents = self.visibility = None


class Batch(list):
    """Transient metadata for a single encode -> forward pair."""

    def __init__(self, rows, links, predictions=None):
        super().__init__(rows)
        self.links = links
        self.predictions = predictions
        # Compacting token arrays preserves the state arrays. Reordering
        # or replacing states invalidates the positional links.
        self.states = tuple(o.state for o in self) if predictions is not None else ()

    def __reduce__(self):
        # Workers pass only CPU rows and indices through their pipes.
        return type(self), (list(self), self.links)


class Inputs(tuple):
    """Keep the tensor layout identical for the actor and critic."""

    def __new__(cls, inputs, links, predictions):
        result = super().__new__(cls, inputs)
        result.links = links
        result.predictions = predictions
        return result

    def __reduce__(self):
        return tuple, (tuple(self),)


def attach(inputs, rows):
    if not isinstance(rows, Batch) or rows.predictions is None:
        return inputs
    predictions, rows.predictions = rows.predictions, None
    if (
        torch.is_grad_enabled()
        or not rows.links
        or len(rows.states) != len(rows)
        or any(o.state is not s for o, s in zip(rows, rows.states, strict=True))
    ):
        return inputs
    return Inputs(inputs, rows.links, predictions)


def consume(inputs, model, seat_memory):
    if not isinstance(inputs, Inputs):
        return None
    source, inputs.predictions = inputs.predictions, None
    if (
        source is None
        or source.owner() is not model
        or seat_memory is not None
        or torch.is_grad_enabled()
    ):
        return None
    return source


def combine(saved, fresh, index):
    """Preserve the named tuples used by the tile predictor."""
    if saved is None:
        return None
    if isinstance(saved, tuple):
        values = [
            combine(v, None if fresh is None else fresh[i], index)
            for i, v in enumerate(saved)
        ]
        return type(saved)(*values) if hasattr(saved, "_fields") else tuple(values)
    if fresh is not None:
        saved = torch.cat((saved, fresh))
    return saved.index_select(0, index)


def complete(fn, args, links, source, *, quote_width=None, same_choices=False):
    """Run the predictor on missing rows only, restoring the original order."""
    # Passing on a draw offer and its hypothetical discard have the same
    # public history but different private discard features.
    same_choices = same_choices or quote_width is not None
    if isinstance(links, DeviceLinks):
        return links.complete(fn, args, source, quote_width, same_choices)
    shared = {i: j for i, j, same in links if same or not same_choices}
    if not shared:
        return fn(*args)
    state = args[0]
    saved = source.opponents if quote_width is None else source.visibility
    missing = [i for i in range(len(state)) if i not in shared]
    fresh = None
    if missing:
        idx = torch.tensor(missing).to(state.device, non_blocking=True)
        fresh = fn(*(x.index_select(0, idx) if torch.is_tensor(x) else x for x in args))
        shared.update((i, source.size + j) for j, i in enumerate(missing))
    if quote_width is not None and quote_width != saved.size(1):
        # The two batches may have different maximum numbers of wait quotes.
        saved = F.pad(saved, (0, 0, 0, quote_width - saved.size(1)))
    order = [shared[i] for i in range(len(state))]
    if not missing and order == list(range(source.size)):
        return saved
    return combine(
        saved, fresh, torch.tensor(order).to(state.device, non_blocking=True)
    )


class DeviceLinks:
    """One-based preview IDs for decline or declaration on each parent."""

    def __init__(self, lookup, shared, reach):
        self.lookup = lookup
        self.shared = shared
        self.reach = reach

    def complete(self, fn, args, source, quote_width, same_choices):
        scores = quote_width is not None
        known = self.reach if same_choices else self.shared
        if not known:
            return fn(*args)
        saved = source.visibility if scores else source.opponents
        key = self.lookup
        # Declaration previews precede all projected hands in the layout.
        valid = (key > 0) & (key <= self.reach if same_choices else True)
        missing = len(key) - known
        fresh = None
        if missing:
            idx = valid.int().argsort(stable=True)[:missing]
            fresh = fn(
                *(x.index_select(0, idx) if torch.is_tensor(x) else x for x in args)
            )
        if scores and quote_width != saved.size(1):
            saved = F.pad(saved, (0, 0, 0, quote_width - saved.size(1)))
        order = torch.where(
            valid, key.long() - 1, (~valid).long().cumsum(0) + source.size - 1
        )
        return combine(saved, fresh, order)
