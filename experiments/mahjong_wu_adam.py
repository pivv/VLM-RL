"""Resume WU with permanently widened settlement inputs."""

import torch

from vlm_rl.envs.mahjong.calculated_hand import SETTLEMENT_COLUMNS


def _moments(base, tail, left, right):
    if not left and not right:
        return {}
    first = int(left["step"]) if left else 0
    second = int(right["step"]) if right else 0
    merged = {"step": left["step"] if left else right["step"].new_zeros(())}
    if first != second:
        # Both halves now receive gradients together, so the offset is constant.
        merged["settlement_clock"] = (tail.size(1), second - first)
    for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
        if key in left or key in right:
            merged[key] = torch.cat(
                (
                    left[key] if left else torch.zeros_like(base),
                    right[key] if right else torch.zeros_like(tail),
                ),
                1,
            )
    return merged


def upgrade(policy, saved):
    """Convert a split checkpoint or enable settlement on an older WU run once."""
    weights = saved["policy"]
    split = any(extra in weights for extra, _ in SETTLEMENT_COLUMNS.values())
    if saved["config"].get("rival_settlement") and not split:
        return
    names = dict(policy.named_parameters())
    optimizer = saved["optimizer"]
    (group,) = optimizer["param_groups"]
    # Parameter IDs are positional. Recover them before dropping the four
    # extra tensors. Newer unrelated modules are added by upgrade_opponent_style.
    extra_names = {extra for extra, _ in SETTLEMENT_COLUMNS.values()}
    order = [k for k in weights if k in names or k in extra_names]
    if [k for k in order if k not in extra_names] != [k for k in names if k in weights]:
        raise ValueError("unexpected parameter order in WU settlement checkpoint")
    ids = dict(zip(order, group["params"], strict=True))
    state = optimizer["state"]
    for name, (extra, width) in SETTLEMENT_COLUMNS.items():
        if name not in weights:
            # The response predictor itself is being added in this upgrade.
            continue
        base = weights[name]
        tail = weights.pop(extra) if split else base.new_zeros(base.size(0), width)
        if tail.size(1) != width or base.size(1) + width != names[name].size(1):
            raise ValueError(f"incompatible WU settlement inputs for {name}")
        weights[name] = torch.cat((base, tail), 1)
        left = state.get(ids[name], {})
        right = state.pop(ids[extra], {}) if split else {}
        if left or right:
            state[ids[name]] = _moments(base, tail, left, right)
    group["params"] = [ids[k] for k in order if k not in extra_names]


class SettlementAdam(torch.optim.Adam):
    """Keep Adam bias correction exact when old columns have different ages.

    Only the optimizer needs column views. All model weights, gradients and
    saved moments stay contiguous. Fresh runs use the ordinary Adam step.
    """

    _columns = None

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self._columns = {}
        for param, state in self.state.items():
            if "settlement_clock" not in state:
                continue
            width, offset = state["settlement_clock"]
            sizes = (param.size(1) - width, width)
            views = param.detach().split(sizes, 1)
            moments = {
                k: v.split(sizes, 1)
                for k, v in state.items()
                if k not in ("step", "settlement_clock")
            }
            clocks = (state["step"], state["step"] + offset)
            states = [
                dict(step=clocks[i], **{k: v[i] for k, v in moments.items()})
                for i in range(2)
            ]
            self._columns[param] = sizes, views, states

    def step(self, closure=None):
        if not self._columns:
            return super().step(closure)
        # VRPO selects the current learning rates before this call. Both
        # views inherit the same group and share the already clipped gradient.
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        original = self.param_groups
        groups = []
        try:
            for group in original:
                params = []
                for p in group["params"]:
                    if p not in self._columns or p.grad is None:
                        params.append(p)
                        continue
                    sizes, views, states = self._columns[p]
                    for view, grad, state in zip(views, p.grad.split(sizes, 1), states):
                        view.grad = grad
                        self.state[view] = state
                        params.append(view)
                groups.append(dict(group, params=params))
            self.param_groups = groups
            super().step()
        finally:
            self.param_groups = original
            for _, views, _ in self._columns.values():
                for view in views:
                    view.grad = None
                    self.state.pop(view, None)
        return loss
