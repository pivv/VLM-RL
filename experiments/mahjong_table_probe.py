"""Mask decision-side keys after feature construction, without touching observers."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.mahjong_forecast_probe import sample
from experiments.mahjong_mixed import load, policy_from_config
from experiments.mahjong_observer_data import wk_config
from vlm_rl.envs.mahjong.constants import PAD_HAND


def key_groups(policy, tokens):
    """Indices in the table only. Padding is never a test case."""
    roles = tokens[:, PAD_HAND:, 0]
    end = 5 + roles.size(1)
    n = end + 34 * policy.face_memory
    ids = torch.arange(n, device=tokens.device)[None].expand(len(roles), -1)
    first = policy.actor_table.first_discard
    meld = policy.actor_table.first_meld
    public = F.pad(roles, (5, n - end))
    groups = {
        "round": ids == 0,
        "self": ids == 1,
        "opponents": (ids >= 2) & (ids < 5),
        "dora": public == 2,
        "river": (public >= first) & (public < meld),
        "meld": public >= meld,
    }
    if policy.hand_melds:
        groups["meld"] = groups["meld"] & (
            F.pad(tokens[:, PAD_HAND:, 5], (5, n - end)) != 0
        )
    if policy.face_memory:
        groups["faces"] = ids >= end
    return groups


@torch.inference_mode()
def measure(policy, observations, batch=32):
    """Paired first-order sensitivity, not a policy-strength estimate."""
    records = {}
    rms = {}

    def capture(name):
        def hook(module, args):
            x = args[0]
            if x.dim() == 3:
                x = x[:, :PAD_HAND]
            rms.setdefault(name, []).append(x.square().mean().item())

        return hook

    def normalize(module, args):
        x = args[0]
        return (F.layer_norm(x, (x.size(-1),)), *args[1:])

    for start in range(0, len(observations), batch):
        inputs = policy._inputs(observations[start : start + batch])
        groups = key_groups(policy, inputs[1])
        with ExitStack() as stack:
            for name, layer in (
                ("hand", policy.encoder),
                ("decoder", policy.actor_decoder.decoder.layers[0]),
            ):
                stack.callback(layer.register_forward_pre_hook(capture(name)).remove)
            logits, value = policy(inputs)
        ref = logits.softmax(-1)
        for key, mask in [*groups.items(), ("extra_input_norm", None)]:

            def hide(module, args, table, mask=mask):
                return table._replace(bias=table.bias.masked_fill(mask, -torch.inf))

            with ExitStack() as stack:
                if mask is None:
                    for m in (policy.encoder, policy.critic_encoder):
                        stack.callback(m.register_forward_pre_hook(normalize).remove)
                else:
                    for m in (policy.actor_table, policy.critic_table):
                        stack.callback(m.register_forward_hook(hide).remove)
                altered, v = policy(inputs)
            if (
                not torch.equal(altered.isfinite(), logits.isfinite())
                or not v.isfinite().all()
            ):
                raise ValueError("invalid masked forward")
            valid = logits.isfinite().sum(-1) > 1
            if mask is not None:
                valid &= mask.any(-1)
            tv = (altered.softmax(-1) - ref).abs().sum(-1) / 2
            flip = altered.argmax(-1) != logits.argmax(-1)
            records.setdefault(key, []).append(
                torch.stack((tv, flip.float(), (v - value).abs()), -1)[valid]
            )
    result = {}
    for key, parts in records.items():
        r = torch.cat(parts, 0)
        if len(r):
            result[key] = {
                "n": len(r),
                "tv": r[:, 0].mean().item(),
                "changed": int(r[:, 1].sum()),
                "v_mae": r[:, 2].mean().item(),
            }
    return {
        "sensitivity": result,
        "input_rms": {k: (sum(v) / len(v)) ** 0.5 for k, v in rms.items()},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--limit", type=int, default=128)
    ap.add_argument("--seed", type=int, default=1222)
    ap.add_argument("--matches", type=int, default=10)
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    files = sorted(
        p for p in args.folder.glob("*-0.json") if int(p.stem.split("-")[0]) % 5 == 4
    )[: args.matches]
    if not files or args.limit < 1:
        ap.error("need held-out match files and a positive limit")
    examples, _ = sample(files, args.limit, args.seed)
    observations = [o for _, o in examples if o.choices[0].kind == "discard"]
    if args.checkpoint:
        policy = load(args.checkpoint)
    else:
        policy = policy_from_config(wk_config("WQ")).eval()
    print(
        json.dumps(
            dict(
                checkpoint=str(args.checkpoint) if args.checkpoint else None,
                files=[p.name for p in files],
                limit=args.limit,
                seed=args.seed,
                **measure(policy, observations),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
