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
    rel = "thrown_model/0/netThrown_epoch_25_single.pth"
    model_dir = tmp_path / "custom models"
    target = model_dir / rel
    src = tmp_path / "web.pth"
    src.write_bytes(b"checkpoint")
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    manifest = tmp_path / "docs" / "mahjong-checkpoints.sha256"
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
    assert install(src) == 0
    assert target.read_bytes() == src.read_bytes()
    assert install() == 0
    target.write_bytes(b"existing")
    assert install(src) != 0
    assert target.read_bytes() == b"existing"
