"""Load the original greedy Mahjong models from local checkpoints."""

import os
from pathlib import Path

import torch

from legacy.mahjong.inference.hand_network import HandModel
from legacy.mahjong.inference.player import SimpleDeepAIPlayer
from legacy.mahjong.inference.rank_network import RankModel
from legacy.mahjong.inference.thrown_network import ThrownModel

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINTS = (
    "hand_model/netHand_epoch_5_single.pth",
    "thrown_model/0/netThrown_epoch_25_single.pth",
    "thrown_model/1/netThrown_epoch_20_single.pth",
    "rank_model/netRank_epoch_100.pth",
)


def model_dir():
    if path := os.getenv("MAHJONG_MODEL_DIR"):
        return Path(path)
    return ROOT / "model"


def load_models(directory=None, *, check_rank=False, device="cpu"):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA not available to PyTorch {torch.__version__}. Check GPU visibility in the server shell."
        )
    models = []
    for name, make in zip(
        CHECKPOINTS,
        (HandModel, lambda: ThrownModel(0), lambda: ThrownModel(1), RankModel),
        strict=True,
    ):
        if not check_rank and make is RankModel:
            break
        path = (directory or model_dir()) / name
        if path.with_suffix(".pt").is_file():
            path = path.with_suffix(".pt")
        if not path.is_file():
            raise FileNotFoundError(f"웹 AI 가중치 없음  {path} (또는 .pt)")
        model = make()
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model.eval().requires_grad_(False)
        models.append(model.to(device))
    return models


def make_player(models):
    return SimpleDeepAIPlayer(
        next(models[0].parameters()).device, *models[:3], is_greedy=True, do_meld=True
    )


if __name__ == "__main__":
    from vlm_rl.envs.mahjong import MahjongEnv

    torch.set_num_threads(2)
    models = load_models(check_rank=True)
    for m in models:
        print(m.__class__.__name__, sum(p.numel() for p in m.parameters()))
    print(models[-1](torch.zeros(1, 9)))
    e = MahjongEnv()
    obs = e.reset(12)
    print(obs.hand)
    bot = make_player(models)
    print(bot.play(0, e._state.board, e._state.offer))
