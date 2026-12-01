"""Work with the example models shipped in the MODFLOW 6 release.

The release's ``examples/`` folder holds ready-to-run MF6 input files. These
helpers copy one into ``models/`` (so the release stays untouched), run it, and
load it back into FloPy.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import flopy

from gwmodel.config import Settings, load_settings


def list_examples(settings: Settings | None = None, prefix: str = "ex-gwf") -> list[str]:
    """Names of the release example folders, e.g. ``ex-gwf-twri01``."""
    s = settings or load_settings()
    if s.examples_dir is None or not s.examples_dir.exists():
        raise FileNotFoundError("modflow.examples_dir is not set or does not exist")
    return sorted(p.name for p in s.examples_dir.iterdir() if p.is_dir() and p.name.startswith(prefix))


def copy_example(
    name: str, dest: str | Path | None = None, settings: Settings | None = None, overwrite: bool = True
) -> Path:
    """Copy the MF6 input files of release example ``name`` to ``dest``.

    ``dest`` defaults to ``models/<name>/release``. The ``mf2005`` subfolder and
    ``run.sh`` from the release are skipped.
    """
    s = settings or load_settings()
    src = s.examples_dir / name
    if not src.is_dir():
        raise FileNotFoundError(f"No example '{name}' in {s.examples_dir}")
    dest = Path(dest) if dest else s.models_dir / name / "release"
    if dest.exists() and overwrite:
        shutil.rmtree(dest)
    shutil.copytree(src, dest, ignore=shutil.ignore_patterns("mf2005", "run.sh"), dirs_exist_ok=True)
    return dest


def run_mf6(ws: str | Path, settings: Settings | None = None, silent: bool = True) -> Path:
    """Run ``mf6`` in folder ``ws`` (which must contain ``mfsim.nam``).

    Returns ``ws``. Raises if MF6 does not report normal termination. The
    simulation log is ``ws/mfsim.lst``; each model's budget is in its own
    ``<model>.lst``.
    """
    s = settings or load_settings()
    ws = Path(ws)
    result = subprocess.run([str(s.mf6)], cwd=ws, capture_output=True, text=True, check=False)
    if not silent:
        print(result.stdout)
    if "Normal termination" not in result.stdout:
        raise RuntimeError(f"mf6 failed in {ws}:\n{result.stdout[-2000:]}\n{result.stderr}")
    return ws


def load_simulation(ws: str | Path, settings: Settings | None = None) -> flopy.mf6.MFSimulation:
    """Load an MF6 simulation from ``ws`` with the repo's mf6 executable attached."""
    s = settings or load_settings()
    return flopy.mf6.MFSimulation.load(sim_ws=str(ws), exe_name=str(s.mf6), verbosity_level=0)
