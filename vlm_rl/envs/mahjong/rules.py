"""Presets for the ranked four-player tables. Scores use hundreds of points."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Rules:
    name: str
    return_score: int
    uma: tuple[int, int]
    triple_ron: bool = False
    rob_concealed_orphans: bool = False
    double_yakuman: bool = False
    split_liability: bool = False


TENHOU = Rules("tenhou", 300, (20, 10))
MAJSOUL = Rules(
    "majsoul",
    250,
    (15, 5),
    triple_ron=True,
    rob_concealed_orphans=True,
    double_yakuman=True,
    split_liability=True,
)


def rules_for(name: str) -> Rules:
    if name == "tenhou":
        return TENHOU
    if name == "majsoul":
        return MAJSOUL
    raise ValueError("천봉룰 또는 작혼룰을 선택해 주세요.")
