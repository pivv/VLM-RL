"""Advance every ready table once, while its neighbours plan a follow-up.

A preview tick does not step the environment, consume a policy RNG draw, earn
reward, or start a new GAE window. The next tick must consume the resolved
choices on the same physical table, regardless of compaction or batch width.
"""

import os

import torch

from experiments import mahjong_wu_graph as accel
from vlm_rl.envs.mahjong import call_preview, wu_jobs


def enabled():
    return os.getenv("WU_ROLLING_PREVIEW", "0") == "1"


def preview_routes(state, slots, columns, sizes, owners, models, held):
    codes = state[:, 152:258:2].index_select(0, slots)
    count = state[:, 19].index_select(0, slots)
    reach = (((codes & 15) == 2) & (columns < count[:, None])).any(1)
    need = (sizes[:, 2] > 0) | reach
    held = (owners < models) & ~held & need
    return held, torch.where(held | (owners >= models), owners + models, owners)


class Rolling:
    def __init__(self, ids):
        self.ids = ids
        self.held = torch.zeros_like(ids, dtype=torch.bool)
        # 53 physical actions plus one same-hand riichi choice. Each
        # continuation stores two indices, risks and public visibility.
        self.picks = torch.empty(
            (len(ids) * 54, 1 + call_preview.RISK_WIDTH),
            device=ids.device,
            dtype=torch.float32,
        )
        self.valid = torch.zeros_like(self.picks[:, 0], dtype=torch.bool)
        self.columns = torch.arange(53, device=ids.device)

    def schedule(self, engine, slots, walls, owners, models):
        """Stable groups [ready models, preview models, forced/inactive]."""
        plan = wu_jobs.Scheduled(engine, slots, walls, owners, models, None)
        # Count jobs already distinguishes a pass with a follow-up from
        # a pass that returns play to the table or a forced riichi discard.
        # A declaration can also occur among ordinary discards, with no post.
        state = torch.as_tensor(engine.states)
        self.held, plan.group = accel.dispatch(
            preview_routes,
            state,
            slots,
            self.columns,
            plan.sizes,
            owners,
            models,
            self.held,
        )
        plan.groups = 2 * models
        return plan

    @staticmethod
    def keys(request):
        b = request.builder
        # The input kernel emits compact preview rows in view order.
        # meta columns 0/1 are the local parent lane and physical post action.
        meta = b.tables[0]
        ids = (b.tables[7][:, 4] == 0).int().argsort(stable=True)[: b.preview_rows]
        parents = meta.index_select(0, ids)[:, :2].long()
        spec = torch.as_tensor(request.dispatch.specs)
        physical = spec[:, 0].long().index_select(0, parents[:, 0]) // 2
        return physical * 54 + parents[:, 1] + 1

    def save(self, request, values):
        keys = self.keys(request)
        torch._assert_async(
            ~self.valid.index_select(0, keys).any(), "duplicate WU continuation"
        )
        self.picks.index_copy_(0, keys, values)
        self.valid.index_fill_(0, keys, True)

    def resolve(self, request):
        builder = request.builder
        if not builder.preview_rows:
            return builder.resolve()
        keys = self.keys(request)
        torch._assert_async(
            self.valid.index_select(0, keys).all(), "missing WU continuation"
        )
        self.valid.index_fill_(0, keys, False)
        return builder.resolve(self.picks.index_select(0, keys))

    def finish(self):
        torch._assert_async(~self.valid.any(), "unconsumed WU continuations")
