"""Load repository settings and locate the MODFLOW 6 executables."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SETTINGS = REPO_ROOT / "config" / "settings.yaml"


@dataclass(frozen=True)
class Settings:
    bin_dir: Path
    examples_dir: Path | None
    data_dir: Path
    models_dir: Path

    @property
    def mf6(self) -> Path:
        """Path to the mf6 executable (MF6_EXE env var wins)."""
        env = os.environ.get("MF6_EXE")
        if env:
            return Path(env)
        return self._exe("mf6")

    @property
    def zbud6(self) -> Path:
        return self._exe("zbud6")

    @property
    def libmf6(self) -> Path:
        return self.bin_dir / "libmf6.dylib"

    def _exe(self, name: str) -> Path:
        candidate = self.bin_dir / name
        if candidate.exists():
            return candidate
        found = shutil.which(name)
        if found:
            return Path(found)
        raise FileNotFoundError(
            f"Could not find '{name}' in {self.bin_dir} or on PATH. "
            "Set modflow.bin_dir in config/settings.yaml or the MF6_BIN_DIR env var."
        )

    def model_ws(self, name: str) -> Path:
        """Workspace directory for a generated model, created if needed."""
        ws = self.models_dir / name
        ws.mkdir(parents=True, exist_ok=True)
        return ws


def load_yaml(path: str | Path) -> dict:
    """Read a model config YAML. Relative paths resolve against ``config/``."""
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = REPO_ROOT / "config" / path
    with open(path) as f:
        return yaml.safe_load(f)


def _resolve(p: str | None) -> Path | None:
    if p is None:
        return None
    path = Path(p).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


@cache
def load_settings(path: str | Path = DEFAULT_SETTINGS) -> Settings:
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    mf = cfg.get("modflow", {})
    paths = cfg.get("paths", {})
    bin_dir = os.environ.get("MF6_BIN_DIR") or mf.get("bin_dir")
    if not bin_dir:
        raise ValueError("modflow.bin_dir is not set in settings.yaml")
    return Settings(
        bin_dir=_resolve(bin_dir),
        examples_dir=_resolve(mf.get("examples_dir")),
        data_dir=_resolve(paths.get("data_dir", "data")),
        models_dir=_resolve(paths.get("models_dir", "models")),
    )
