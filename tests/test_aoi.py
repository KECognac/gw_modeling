"""Phase 3: the Lower Poudre AOI model builds and runs from cached data.

Skipped unless the downloads are already cached in data/raw/lower_poudre/
(run ``python scripts/build_aoi.py config/aoi_lower_poudre.yaml`` once), so the
test suite never hits the network.
"""

import numpy as np
import pytest

from gwmodel import load_settings
from gwmodel.config import load_yaml
from gwmodel.models.aoi import build_aoi, prepare_inputs, residual_stats, simulated_heads_at
from gwmodel.post.budget import percent_discrepancy

CFG = load_yaml("aoi_lower_poudre.yaml")
RAW = load_settings().data_dir / "raw" / CFG["name"]
pytestmark = pytest.mark.skipif(not (RAW / "dwr_measurements_1900.parquet").exists(),
                                reason="AOI data not downloaded yet")


@pytest.fixture(scope="module")
def inputs():
    from gwmodel.data.fetch import fetch_aoi_data

    return prepare_inputs(CFG, fetch_aoi_data(CFG, verbose=False))


def test_inputs(inputs):
    act = inputs.idomain[0] == 1
    assert act.sum() > 10_000
    assert np.all(np.diff(inputs.river.stage) <= 1e-9), "river stage must not rise downstream"
    assert np.all(inputs.drains.elev.to_numpy() > inputs.botm[0][inputs.drains.row, inputs.drains.col])
    assert (inputs.recharge >= 0).all()
    t1 = (inputs.top - inputs.botm[0])[act]
    assert t1.min() >= 5.0 - 1e-9 and 8.0 < np.median(t1) < 20.0, "layer 1 from well depths"
    if CFG["streams"]["river"].get("package") == "sfr":
        assert inputs.river_inflow.shape == (inputs.tdis.nper,) and (inputs.river_inflow > 0).all()
        assert {"diversion", "return"} <= set(inputs.river_flows.role)
        assert inputs.river_flow_rates.shape == (inputs.tdis.nper, len(inputs.river_flows))
    w = inputs.wells
    assert {"metered", "unmetered"} <= set(w.kind) and inputs.pumping.shape == (inputs.tdis.nper, len(w))
    assert (inputs.pumping >= 0).all() and inputs.pumping[0].sum() > 0
    g = inputs.ghb
    assert len(g) > 50, "eastern-divide GHB cells"
    assert np.all(g.bhead.to_numpy() > inputs.botm[0][g.row, g.col])
    assert np.all(g.bhead.to_numpy() < inputs.top[g.row, g.col])
    assert inputs.tdis.nper == 1 + 14 * 12
    assert len(inputs.heads_longterm) > 100


def test_steady_run(inputs, tmp_path):
    sim = build_aoi(CFG, inputs, tmp_path, load_settings().mf6)
    sim.write_simulation(silent=True)
    ok, buff = sim.run_simulation(silent=True)
    assert ok, "\n".join(buff[-20:])
    assert abs(percent_discrepancy(tmp_path / f"{sim.model_names[0]}.lst")) < 0.5
    h = sim.get_model().output.head().get_data()
    lt = inputs.heads_longterm
    stats = residual_stats(lt.head_median, simulated_heads_at(h, lt))
    # Guard against regressions in the first-pass fit (scaled RMSE < 10% is a common target)
    assert stats["scaled_RMSE_%"] < 10


def test_domain_map(inputs):
    import matplotlib

    matplotlib.use("Agg")
    from gwmodel.data.fetch import fetch_aoi_data
    from gwmodel.post.maps import domain_map

    ax = domain_map(inputs, fetch_aoi_data(CFG, verbose=False), basemap=None)
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert any("GHB" in t for t in labels) and any("Poudre" in t for t in labels)
