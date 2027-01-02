"""Offline Tenhou reader checks, with generated physical tiles and no player logs."""

import json
import random
import sqlite3
import zlib

import numpy as np
import pytest
import torch

from experiments import mahjong_recovery as recovery
from experiments import mahjong_tenhou_source as source
from experiments import mahjong_wu_tenhou as tenhou
from experiments import mahjong_wu_tenhou_fit as observer
from experiments.mahjong_style_joint import stack
from experiments.mahjong_wu_adam import SettlementAdam
from experiments.mahjong_wu_diagnostics import release_top
from experiments.mahjong_wu_tenhou_rows import Hand, xml_rows
from experiments.run_storage import digest, write_json
from vlm_rl.envs.mahjong import vrpo, wu_link

from .test_wu_ftt import build, cli, mixed, options, ppo, setup
from .test_wu_responses import READY, build_policy, deal, read


def game(*, held=True):
    # Seat 1 draws #53. Throw either that fresh tile or the same face's
    # physical copy #52 that it held at the earlier seat-0 prediction.
    deck = list(range(52))
    random.Random(11).shuffle(deck)
    deck[13] = 52
    initial = " ".join(
        f'hai{i}="{",".join(map(str, deck[i * 13 : i * 13 + 13]))}"' for i in range(4)
    )
    xml = (
        f'<mjloggm><GO type="169"/><INIT {initial} '
        'oya="0" seed="0,0,0,1,1,108" ten="250,250,250,250"/>'
        f"<T60/><D60/><U53/><E{52 if held else 53}/>"
        '<RYUUKYOKU sc="250,0,250,0,250,0,250,0"/></mjloggm>'
    )
    return zlib.compress(xml.encode())


def test_held_copy_and_no_future_leak():
    a, b = (
        next(iter(xml_rows(game(held=held), 4, random.Random(0))))
        for held in (True, False)
    )
    for i in range(7):
        np.testing.assert_array_equal(a[i], b[i])

    def release(row):
        return row[7][wu_link.INTERACTION + 1 :].reshape(4, 24)[1, 3]

    assert release(a) == 13 and release(b) == 34
    assert a[7][wu_link.HIDDEN_DORA][1] & 64
    np.testing.assert_array_equal(a[7][wu_link.HIDDEN_DORA], b[7][wu_link.HIDDEN_DORA])


def test_release_top_uses_rivals_and_splits_ties():
    link = torch.full((1, wu_link.WIDTH), -1, dtype=torch.int16)
    link[0, 63:66] = torch.tensor([2, 1, 1])
    scores = torch.zeros(1, 4, 34)
    scores[0, 1, :2] = 1
    scores[0, 1, 4] = 2
    released = torch.full((1, 4, 34), -1)
    released[0, :2] = 0
    released[0, 1, 0] = 1
    result = release_top(scores, released, link)
    assert result.tolist() == pytest.approx([1, 0, 1 / 34, 1, 0.5, 1 / 3])


def test_public_observer_matches_actor_and_unchanged_choices():
    table = deal(READY, [31])
    v = table.observation
    cut = next(c for c in v.choices if c.kind == "discard")
    trace = Hand()
    trace.cut(table.board, v, cut.tiles[0], False, True)
    batch = stack(list(trace.finish(v.scores, [])))
    m = build_policy("--public-interaction", "--public-latent")
    with torch.no_grad():
        expected = read(m, m._inputs([v]))
        actual = observer.predict(m, batch)[0]
        for a, b in zip(actual[:3], expected[2:5], strict=True):
            torch.testing.assert_close(a, b)
        torch.testing.assert_close(actual[3].interaction, expected[-1].interaction)
        result = observer.choices(m, [v], 1)
        change = observer.changes([v], result, result)
        assert change["face_cosine"] == pytest.approx(1.0)
        assert change["changed"] == 0 and change["riichi"] == 1


def test_heldout_split_freeze_and_immutable_source(tmp_path):
    database = tmp_path / "sample.db"
    db = sqlite3.connect(database)
    db.execute("create table logs(id text primary key,log blob)")
    db.executemany(
        "insert into logs values(?,?)",
        [(f"2024020100gm-00a9-0000-{i:08x}", game()) for i in range(80)],
    )
    db.commit()
    db.close()
    train, valid = source.split([database], 0, 2, 11)
    other, held = source.split([database], 5, 2, 23)
    assert set(other) <= set(train) and held == valid and set(held).isdisjoint(train)
    parent, dst, control = (tmp_path / p for p in ("parent", "adapted", "control"))
    run = setup("--ftt-model", "--public-interaction", "--public-latent")
    cfg = ppo.training_config(build(run))
    model = mixed.policy_from_config(cfg)
    opt = SettlementAdam(model.parameters())
    for name, p in model.named_parameters():
        if name.startswith(("actor_latent.", "opponents.tiles.interaction.")):
            p.grad = torch.ones_like(p)
    opt.step()
    parent.mkdir()
    (parent / "fleet").touch()
    (parent / "metrics.jsonl").write_text('{"iteration":1}\n')
    (parent / "models").mkdir()
    placement = parent / "models/placement.pt"
    placement.write_bytes(b"unchanged")
    run["fork"] = {
        "placement": {"source": "old", "step": 1, "sha256": digest(placement)}
    }
    write_json(parent / "run.json", run)
    recovery.commit(
        parent,
        {
            "config": cfg,
            "iteration": 1,
            "policy": model.state_dict(),
            "optimizer": opt.state_dict(),
        },
        False,
    )
    before = digest(parent / "recovery-0001.pt")
    tenhou.main(
        [
            "--from",
            str(parent),
            "--out",
            str(dst),
            "--control-out",
            str(control),
            "--data",
            str(database),
            "--device",
            "cpu",
            "--games",
            "3",
            "--validation",
            "2",
            "--workers",
            "0",
            "--selfplay",
            "0",
        ]
    )
    assert digest(parent / "recovery-0001.pt") == before
    for target in (dst, control):
        report = json.loads((target / "tenhou.json").read_text())
        assert report["source"]["sha256"] == before
        assert report["training"]["rows"] == 6
        assert "interaction_hit" in report["checks"]["tenhou"]["after"]
        meta = json.loads((target / "run.json").read_text())
        assert meta["fork"]["tenhou"]["trained"] == (target == dst)
        assert digest(target / "models/placement.pt") == digest(placement)
        saved = recovery.recover(target)
        resumed = options.settings(
            cli("--critic-mode", "vrpo", "--practice-pack", "4", "--ftt-model"),
            2,
            meta,
            completed=1,
        )
        new = ppo.training_config(build(resumed))
        new["out"] = str(target)
        assert new["wu_predictor_lr_factor"] == 0
        assert ppo.compatible_resume(saved["config"], new, completed=1)
        changed = [
            k
            for k, p in model.state_dict().items()
            if not torch.equal(p, saved["policy"][k])
        ]
        assert bool(changed) == (target == dst)
        assert all(vrpo._opponent_predictor(k) for k in changed)
        for i, name in enumerate(dict(model.named_parameters())):
            if name.startswith("actor_latent.") or name in changed:
                assert (i in saved["optimizer"]["state"]) == (
                    name.startswith("actor_latent.")
                )
