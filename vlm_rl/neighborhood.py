"""Offline diagnostics for fixed discrete action identities in a frozen latent space."""

from dataclasses import dataclass

import torch
from torch.nn.functional import normalize, one_hot


@dataclass(frozen=True)
class Neighborhood:
    radius: torch.Tensor  # kth cosine distance, all reference observations
    support: torch.Tensor  # number of neighbors with the query's legal set, capped at k
    taken: torch.Tensor  # [queries, actions] counts among those compatible neighbors

    def missing(self, legal, minimum):
        """Fraction of legal actions unobserved nearby. NaN means insufficient evidence."""
        if minimum < 1:
            raise ValueError("minimum must be positive")
        fraction = ((self.taken == 0) & legal).sum(-1) / legal.sum(-1)
        return fraction.masked_fill(self.support < minimum, torch.nan)


class LatentBank:
    """Use disjoint reference visits re-encoded with the same model as the queries."""

    def __init__(self, features, legal, actions):
        if (
            legal.dtype != torch.bool
            or legal.shape[0] != len(features)
            or not (legal.gather(1, actions[:, None]).all())
        ):
            raise ValueError("reference actions must be legal")
        self.features = normalize(features.detach().double())
        self.legal = legal
        self.actions = one_hot(actions, legal.shape[1])

    @torch.no_grad()
    def query(self, features, legal, k=64, chunk=256):
        if not 1 <= k <= len(self.features) or chunk < 1:
            raise ValueError("invalid reference or chunk size")
        if legal.dtype != torch.bool or not legal.any(-1).all():
            raise ValueError("expected nonempty boolean legal masks")
        radii, supports, counts = [], [], []
        for x, mask in zip(features.split(chunk), legal.split(chunk), strict=True):
            distance = (1 - normalize(x.double()) @ self.features.T).clamp_min_(0)
            radii.append(distance.topk(k, largest=False).values[:, -1])
            # Compare masks via set sizes and intersection, without a [Q,N,A] tensor.
            a, b = mask.float(), self.legal.float()
            mismatch = a.sum(1)[:, None] + b.sum(1) - 2 * (a @ b.T)
            d, idx = distance.masked_fill_(mismatch != 0, torch.inf).topk(
                k, largest=False
            )
            valid = d.isfinite()
            supports.append(valid.sum(-1))
            counts.append((self.actions[idx] * valid.unsqueeze(-1)).sum(1))
        return Neighborhood(torch.cat(radii), torch.cat(supports), torch.cat(counts))
