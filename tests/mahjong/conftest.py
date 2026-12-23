"""Build the reference extension outside the source tree, only for parity tests."""

import importlib
import sys
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def legacy(tmp_path_factory):
    import pyximport

    root = tmp_path_factory.mktemp("mahjong_reference")
    package = root / "reference_mahjong"
    package.mkdir()
    (package / "__init__.py").touch()
    source = Path(__file__).resolve().parents[2] / "legacy" / "mahjong"
    for path in source.glob("mahjong_*"):
        code = path.read_text()
        if path.suffix == ".pyx":
            # A hand can generate more than 13 candidates before checking for wins.
            code = code.replace(
                "waiting_type_candidates[13]", "waiting_type_candidates[34]"
            )
        (package / path.name).write_text(code)

    sys.path.insert(0, str(root))
    hooks = pyximport.install(build_dir=str(root / "build"), language_level=3)
    try:
        return importlib.import_module("reference_mahjong.mahjong_game")
    finally:
        pyximport.uninstall(*hooks)
        sys.path.remove(str(root))
