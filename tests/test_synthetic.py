"""Phase 2: synthetic model (steady + transient) and analytical benchmarks."""

import numpy as np
import pandas as pd
import pytest

from gwmodel import load_settings
from gwmodel.analytical import dupuit_recharge_head, theis_drawdown
from gwmodel.config import load_yaml
from gwmodel.models.benchmarks import DupuitSetup, TheisSetup, build_dupuit, build_theis
from gwmodel.models.synthetic import (
    build_synthetic,
    recharge_series,
    time_discretization,
    well_series,
)
from gwmodel.post.budget import budget_table, percent_discrepancy


def _run(sim):
    sim.write_simulation(silent=True)
    ok, buff = sim.run_simulation(silent=True)
    assert ok, "\n".join(buff[-20:])
    return sim


@pytest.fixture(scope="module")
def cfg():
    return load_yaml("synthetic.yaml")


@pytest.fixture(scope="module")
def steady(cfg, tmp_path_factory):
    ws = tmp_path_factory.mktemp("steady")
    return ws, _run(build_synthetic(cfg, ws, load_settings().mf6))


@pytest.fixture(scope="module")
def transient(cfg, tmp_path_factory):
    ws = tmp_path_factory.mktemp("transient")
    return ws, _run(build_synthetic(cfg, ws, load_settings().mf6, transient=True))


# --- synthetic model ---------------------------------------------------------

def test_steady_budget(steady):
    ws, sim = steady
    lst = ws / f"{sim.model_names[0]}.lst"
    assert abs(percent_discrepancy(lst)) < 0.1
    bud = budget_table(lst)
    assert bud["net"].sum() == pytest.approx(0.0, abs=1.0)  # m^3/d
    assert bud.loc["RIV", "net"] < 0, "stream should gain water from the aquifer overall"


def test_steady_heads_reasonable(cfg, steady):
    _, sim = steady
    gwf = sim.get_model()
    h = gwf.output.head().get_data()
    assert np.all(h[:, :, 0] == pytest.approx(cfg["lake"]["stage"]))  # lake cells
    assert np.all(h[0] < gwf.dis.top.array + 1e-6), "water table above land surface"
    assert np.all(h[0] > cfg["grid"]["botm"][0]), "layer 1 went dry"


def test_transient_periods(cfg):
    tdis = time_discretization(cfg, transient=True)
    assert tdis.nper == cfg["time"]["n_months"] + 1
    assert tdis.steady[0] and not any(tdis.steady[1:])
    assert sum(p[0] for p in tdis.perioddata[1:]) == 366 + 365 + 365  # 2020 is a leap year
    rch = recharge_series(cfg, tdis)
    assert rch[0] == cfg["recharge"]["mean"]
    assert np.mean([rch[k] for k in range(1, 13)]) == pytest.approx(cfg["recharge"]["mean"])
    wel = well_series(cfg, tdis)
    assert len(wel[1]) == 1 and len(wel[7]) == 2  # irrigation well off in Jan, on in Jul


def test_transient_budget_and_seasonality(transient):
    ws, sim = transient
    name = sim.model_names[0]
    lst = ws / f"{name}.lst"
    assert abs(percent_discrepancy(lst)) < 0.1
    obs = pd.read_csv(ws / f"{name}.head.obs.csv")
    # Irrigation pumping (May-Sep) should produce a clear seasonal head swing nearby
    assert np.ptp(obs["OBS_IRRIGATION"]) > 0.5


# --- analytical benchmarks ---------------------------------------------------

def test_theis(tmp_path):
    p = TheisSetup()
    sim = _run(build_theis(tmp_path, load_settings().mf6, p))
    obs = pd.read_csv(tmp_path / "theis.head.obs.csv")
    late = obs["time"] > 0.05
    for name, r in sim.obs_radius.items():
        s_sim = -obs[name.upper()].to_numpy()
        s_an = theis_drawdown(r, obs["time"].to_numpy(), p.Q, p.T, p.S)
        assert s_sim[-1] == pytest.approx(s_an[-1], rel=0.03), name
        if r <= 200:
            np.testing.assert_allclose(s_sim[late], s_an[late], rtol=0.02, err_msg=name)


def test_dupuit(tmp_path):
    d = DupuitSetup()
    sim = _run(build_dupuit(tmp_path, load_settings().mf6, d))
    h = sim.get_model().output.head().get_data()[0, 0]
    x = np.arange(d.ncol) * d.delr
    np.testing.assert_allclose(h, dupuit_recharge_head(x, d.L, d.h1, d.h2, d.K, d.W), atol=0.01)
