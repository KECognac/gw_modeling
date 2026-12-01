"""Phase 0 smoke tests: settings load, mf6 runs, FloPy can build and run a model."""

import subprocess

import flopy
import numpy as np

from gwmodel import load_settings


def test_mf6_executable_runs():
    s = load_settings()
    out = subprocess.run([str(s.mf6), "--version"], capture_output=True, text=True, check=True)
    assert "mf6" in out.stdout


def test_flopy_runs_tiny_model(tmp_path):
    """1-layer, 1x10 steady-state model between two constant heads -> linear heads."""
    s = load_settings()
    sim = flopy.mf6.MFSimulation(sim_name="smoke", sim_ws=tmp_path, exe_name=str(s.mf6))
    flopy.mf6.ModflowTdis(sim)
    flopy.mf6.ModflowIms(sim)
    gwf = flopy.mf6.ModflowGwf(sim, modelname="smoke", save_flows=True)
    flopy.mf6.ModflowGwfdis(gwf, nlay=1, nrow=1, ncol=10, delr=1.0, delc=1.0, top=10.0, botm=0.0)
    flopy.mf6.ModflowGwfnpf(gwf, k=1.0)
    flopy.mf6.ModflowGwfic(gwf, strt=5.0)
    flopy.mf6.ModflowGwfchd(gwf, stress_period_data=[[(0, 0, 0), 9.0], [(0, 0, 9), 1.0]])
    flopy.mf6.ModflowGwfoc(gwf, head_filerecord="smoke.hds", saverecord=[("HEAD", "ALL")])
    sim.write_simulation(silent=True)
    ok, _ = sim.run_simulation(silent=True)
    assert ok
    head = gwf.output.head().get_data().ravel()
    np.testing.assert_allclose(head, np.linspace(9.0, 1.0, 10), atol=1e-6)
