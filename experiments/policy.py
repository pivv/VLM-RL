import torch
from torch import nn

from vlm_rl.transformer import TransformerActorCritic


class BlackjackTransformer(TransformerActorCritic):
    def __init__(self, width=32, *, causal=False):
        super().__init__(2, width, causal=causal)

    def init_tokens(self, width):
        self.total = nn.Linear(1, width)
        self.dealer = nn.Embedding(11, width)
        self.soft = nn.Embedding(2, width)

    def tokenize(self, obs):
        total, dealer, soft = obs.unbind(-1)
        return torch.stack(
            (
                self.total(total.float().unsqueeze(-1) / 21),
                self.dealer(dealer),
                self.soft(soft),
            ),
            dim=1,
        )


class WagerTransformer(TransformerActorCritic):
    """One token per hand, plus public dealer, wager and decision tokens."""

    def __init__(self, width=32, *, causal=False):
        from vlm_rl.envs.blackjack import ACTIONS

        super().__init__(len(ACTIONS), width, causal=causal)

    def init_tokens(self, width):
        self.card = nn.Embedding(11, width, padding_idx=0)
        self.dealer = nn.Embedding(11, width)
        self.hand_info = nn.Linear(6, width)
        self.context = nn.Linear(4, width)
        self.position = nn.Parameter(torch.randn(4, width) * 0.02)

    def _inputs(self, observations):
        from vlm_rl.envs.blackjack import ACTIONS, INSURE, score

        hands = []
        legal = []
        context = []
        for obs in observations:
            mask = [False] * len(ACTIONS)
            for a in obs.legal:
                mask[a] = True
            legal.append(mask)
            context.append(
                (
                    obs.upcard,
                    obs.insured,
                    INSURE in obs.legal,
                    len(obs.hands) / 4,
                    obs.active / 4,
                )
            )
            rows = []
            for i, (hand, bet) in enumerate(zip(obs.hands, obs.bets, strict=True)):
                total, soft = score(hand)
                rows.append(
                    [
                        hand[0],
                        hand[1] if len(hand) > 1 else 0,
                        total / 21,
                        soft,
                        len(hand) / 21,
                        bet / 2,
                        i == obs.active,
                        len(hand) == 2 and hand[0] == hand[1],
                    ]
                )
            hands.append(rows + [[0.0] * 8] * (4 - len(rows)))
        return tuple(
            torch.tensor(x, device=self.readout.device) for x in (context, hands, legal)
        )

    def tokenize(self, inputs):
        context, hands, _ = inputs
        cards = self.card(hands[:, :, :2].long()).sum(2)
        info = self.hand_info(hands[:, :, 2:].float())
        return torch.cat(
            (
                self.dealer(context[:, 0].long())[:, None],
                self.context(context[:, 1:].float())[:, None],
                cards + info + self.position,
            ),
            1,
        )

    def forward(self, inputs):
        logits, values = super().forward(inputs)
        return logits.masked_fill(~inputs[2], -torch.inf), values
