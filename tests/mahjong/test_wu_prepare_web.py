"""Exercise the offline install without a real checkpoint or network access."""

import hashlib
import os
import shutil
import subprocess
from pathlib import Path


def test_prepare_web_offline(tmp_path):
    root = Path(__file__).resolve().parents[2]
    script = tmp_path / "scripts" / "mahjong_wu.sh"
    script.parent.mkdir()
    shutil.copyfile(root / "scripts" / script.name, script)
    rel = "thrown_model/0/netThrown_epoch_25_single.pt"
    model_dir = tmp_path / "custom models"
    target = model_dir / rel
    src = tmp_path / "web.pth"
    src.write_bytes(b"checkpoint")
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    manifest = tmp_path / "docs" / "mahjong-web-thrown0.sha256"
    manifest.parent.mkdir()
    manifest.write_text(f"{digest}  {rel}\n")

    def install(*args):
        return subprocess.run(
            ["bash", script, "prepare-web", *args],
            env={
                **os.environ,
                "WU_ARENA_OFFLINE": "1",
                "MAHJONG_MODEL_DIR": str(model_dir),
            },
            check=False,
            capture_output=True,
        ).returncode

    assert install() != 0
    assert install(script) != 0
    assert not list(target.parent.iterdir())
    legacy = target.with_suffix(".pth")
    legacy.write_bytes(b"legacy")
    assert install(src) == 0
    assert legacy.read_bytes() == b"legacy"
    assert target.read_bytes() == src.read_bytes()
    assert install() == 0
    extra = ["hand_model/hand.pt", "thrown_model/1/other.pt"]
    (manifest.parent / "mahjong-web-player.sha256").write_text(
        "".join(f"{digest}  {name}\n" for name in extra)
    )
    bundle = tmp_path / "bundle"
    for name in extra:
        (bundle / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, bundle / name)
    assert install("--player", bundle) == 0
    assert install("--player") == 0
    assert all((model_dir / name).read_bytes() == src.read_bytes() for name in extra)
    target.write_bytes(b"existing")
    assert install(src) != 0
    assert target.read_bytes() == b"existing"


def test_web_audit_prefers_zip_and_never_disables_weights_only(tmp_path, monkeypatch):
    import pickle

    import pytest
    import torch

    from experiments.mahjong_wu_audit_diagnosis import load_web
    from play.mahjong import model

    monkeypatch.setenv("MAHJONG_MODEL_DIR", str(tmp_path))
    legacy = tmp_path / model.CHECKPOINTS[1]
    legacy.parent.mkdir(parents=True)
    legacy.write_bytes(b"legacy")
    archive = legacy.with_suffix(".pt")
    loader = torch.load

    def zip_only(path, **kwargs):
        assert kwargs == {"map_location": "cpu", "weights_only": True}
        if path == legacy:
            raise pickle.UnpicklingError("not a ZIP file")
        return loader(path, **kwargs)

    monkeypatch.setattr(torch, "load", zip_only)
    monkeypatch.setattr(model, "ThrownModel", lambda _: torch.nn.Linear(1, 1))
    monkeypatch.setattr(model, "SimpleDeepAIPlayer", lambda device, hand, net, aux: net)
    with pytest.raises(SystemExit, match="prepare-web"):
        load_web("cpu")
    reference = torch.nn.Linear(1, 1)
    torch.save(reference.state_dict(), archive)
    actual = load_web("cpu")
    torch.testing.assert_close(actual.state_dict(), reference.state_dict())


def test_duel_resolves_independent_arena_snapshots(tmp_path):
    import pytest

    from experiments import mahjong_wu_compare as arena

    file = tmp_path / "arena-progress/0176/model.pt"
    file.parent.mkdir(parents=True)
    file.touch()
    assert arena.resolve(Path(f"{tmp_path}@176"), "latest") == file
    assert arena.resolve(file.parent, "latest") == file
    with pytest.raises(FileNotFoundError, match="0177"):
        arena.resolve(Path(f"{tmp_path}@177"), "latest")
