"""Phase 1: release TWRI example runs, and the FloPy rebuild reproduces it."""

import numpy as np
import pytest

from gwmodel import load_settings
from gwmodel.examples import copy_example, list_examples, load_simulation, run_mf6
from gwmodel.models.twri import NAME, build_twri
from gwmodel.post.budget import budget_table, percent_discrepancy


@pytest.fixture(scope="module")
def release_heads(tmp_path_factory):
    ws = copy_example(NAME, dest=tmp_path_factory.mktemp("release"))
    run_mf6(ws)
    sim = load_simulation(ws)
    return ws, sim.get_model().output.head().get_data()


def test_example_listed():
    assert NAME in list_examples()


def test_release_budget_closes(release_heads):
    ws, _ = release_heads
    lst = ws / f"{NAME}.lst"
    assert abs(percent_discrepancy(lst)) < 0.01
    bud = budget_table(lst)
    # Recharge = 3e-8 ft/s * 5000^2 ft^2 per cell over 210 layer-1 cells: the 15
    # constant-head cells in column 1 receive none (MF6 ignores stresses on CHD cells).
    assert bud.loc["RCHA", "in"] == pytest.approx(3e-8 * (225 - 15) * 5000.0**2)
    assert bud.loc["WEL", "out"] == pytest.approx(75.0)  # 15 wells x 5 ft^3/s
    # Steady state: what comes in goes out through CHD, DRN and WEL
    assert bud["net"].sum() == pytest.approx(0.0, abs=1e-3)


def test_flopy_rebuild_matches_release(release_heads, tmp_path):
    _, h_release = release_heads
    sim = build_twri(tmp_path, exe=load_settings().mf6)
    sim.write_simulation(silent=True)
    ok, _ = sim.run_simulation(silent=True)
    assert ok
    h_flopy = sim.get_model().output.head().get_data()
    np.testing.assert_allclose(h_flopy, h_release, atol=1e-6)
