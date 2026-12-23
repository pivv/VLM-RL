"""Discrete action Transformer actor-critic over public observation tokens."""

import torch
from torch import nn
from torch.distributions import Categorical


class DiscreteActorCritic(nn.Module):
    """Shared categorical policy interface for fixed or per-state action sets."""

    def act_batch(self, observations):
        logits, values = self(self._inputs(observations))
        dist = Categorical(logits=logits)
        actions = dist.sample()
        return list(
            zip(
                actions.tolist(),
                dist.log_prob(actions).tolist(),
                values.tolist(),
                strict=True,
            )
        )

    def act(self, obs):
        return self.act_batch([obs])[0]

    def value(self, obs):
        return self(self._inputs([obs]))[1].item()

    def evaluate(self, observations, actions):
        logits, values = self(self._inputs(observations))
        dist = Categorical(logits=logits)
        return (
            dist.log_prob(torch.tensor(actions, device=logits.device)),
            values,
            dist.entropy(),
        )


class TransformerActorCritic(DiscreteActorCritic):
    def __init__(self, actions: int, width: int, *, causal: bool = False, **features):
        super().__init__()
        self.causal = causal
        self.readout = nn.Parameter(torch.randn(1, 1, width) * 0.1)
        self.init_tokens(width, **features)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                width,
                4,
                2 * width,
                dropout=0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            ),
            num_layers=2,
            norm=nn.LayerNorm(width),
            enable_nested_tensor=False,
        )
        self.actor = nn.Linear(width, actions)
        self.critic = nn.Linear(width, 1)
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.zeros_(self.actor.bias)

    def init_tokens(self, width, **features):
        raise NotImplementedError

    def tokenize(self, obs):
        """Return fixed-length public tokens [batch, tokens, width]."""
        raise NotImplementedError

    def encode(self, obs):
        """Shared decision representation [batch, width] before both heads."""
        public = self.tokenize(obs)
        query = self.readout.expand(len(public), -1, -1)
        if self.causal:
            # Decoder-only masked self-attention. The decision must see all inputs.
            x = torch.cat((public, query), dim=1)
            mask = torch.ones(
                (x.size(1), x.size(1)), device=x.device, dtype=torch.bool
            ).triu(1)
            h = self.encoder(x, mask=mask, is_causal=True)[:, -1]
        else:
            h = self.encoder(torch.cat((query, public), dim=1))[:, 0]
        return h

    def forward(self, obs):
        h = self.encode(obs)
        return self.actor(h), self.critic(h).squeeze(-1)

    def _inputs(self, observations):
        return torch.stack([torch.as_tensor(x) for x in observations]).to(
            self.readout.device
        )


class PatchTransformer(TransformerActorCritic):
    """ViT input for fixed stacks of uint8 frames [C,H,W] from the environment."""

    def __init__(self, actions, width=64, channels=4, size=84, patch=12):
        super().__init__(actions, width, channels=channels, size=size, patch=patch)

    def init_tokens(self, width, channels, size, patch):
        if size % patch:
            raise ValueError("image dimensions must be divisible by patch size")
        self.patches = nn.Conv2d(channels, width, patch, stride=patch)
        self.position = nn.Parameter(torch.randn(1, (size // patch) ** 2, width) * 0.02)

    def tokenize(self, obs):
        return (
            self.patches(obs.float() / 255).flatten(2).transpose(1, 2) + self.position
        )
