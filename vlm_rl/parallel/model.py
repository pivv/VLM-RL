"""Shared Transformer architecture for decision makers with private observations."""

from typing import NamedTuple

import flax.linen as nn
import jax
import jax.numpy as jnp


class Tokens(NamedTuple):
    """One seat's view. No opponent's private state, simulator state or rewards."""

    context: jax.Array  # [global features]
    players: jax.Array  # [relative seat, features]
    objects: jax.Array  # [entity, features]
    actions: jax.Array  # [action, features]
    target: jax.Array  # [action], object index or -1


class Encoder(nn.Module):
    width: int
    depth: int
    heads: int

    @nn.compact
    def __call__(self, t):
        x = jnp.concatenate(
            (
                nn.Dense(self.width)(t.context)[:, None, :],
                nn.Dense(self.width)(t.players),
                nn.Dense(self.width)(t.objects),
            ),
            axis=1,
        )
        for _ in range(self.depth):
            h = nn.LayerNorm()(x)
            x = x + nn.MultiHeadDotProductAttention(self.heads)(h)
            h = nn.Dense(2 * self.width)(nn.LayerNorm()(x))
            x = x + nn.Dense(self.width)(nn.gelu(h))
        return nn.LayerNorm()(x)


class Policy(nn.Module):
    width: int = 128
    heads: int = 4
    actor_depth: int = 4
    critic_depth: int = 3
    bins: int = 193

    @nn.compact
    def __call__(self, tokens):
        # Input descriptions are shared, parameters and gradients are independent.
        x = Encoder(self.width, self.actor_depth, self.heads, name="actor")(tokens)
        y = Encoder(self.width, self.critic_depth, self.heads, name="critic")(tokens)
        objects = x[:, 1 + tokens.players.shape[1] :]
        target = objects[jnp.arange(x.shape[0])[:, None], tokens.target.clip(0)]
        target = jnp.where(tokens.target[..., None] >= 0, target, 0.0)
        h = nn.Dense(self.width)(tokens.actions) + nn.Dense(self.width)(target)
        h = nn.gelu(h + nn.Dense(self.width)(x[:, :1]))
        logits = nn.Dense(1, kernel_init=nn.initializers.orthogonal(0.01))(h)[..., 0]
        return logits, nn.Dense(self.bins)(y[:, 0])
