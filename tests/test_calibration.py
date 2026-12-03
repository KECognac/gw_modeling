"""Phase 4: the PEST++ interface for the AOI model builds and reproduces the base model.

Skipped unless the AOI data cache exists and PEST++ / pyemu are installed.
"""

import shutil

import numpy as np
import pytest

from gwmodel import load_settings
from gwmodel.config import load_yaml
from gwmodel.models.aoi import prepare_inputs

CFG = load_yaml("aoi_lower_poudre.yaml")
RAW = load_settings().data_dir / "raw" / CFG["name"]
pytestmark = [
    pytest.mark.skipif(not (RAW / "dwr_measurements_1900.parquet").exists(),
                       reason="AOI data not downloaded yet"),
    pytest.mark.skipif(shutil.which("pestpp-ies") is None, reason="PEST++ not installed"),
]
pyemu = pytest.importorskip("pyemu")


@pytest.fixture(scope="module")
def inputs():
    from gwmodel.data.fetch import fetch_aoi_data

    return prepare_inputs(CFG, fetch_aoi_data(CFG, verbose=False))


@pytest.fixture(scope="module")
def pest_ws(inputs, tmp_path_factory):
    from gwmodel import calibration as cal

    ws = tmp_path_factory.mktemp("calib")
    pst = cal.setup_pest(CFG, inputs, ws, load_settings().mf6)
    return ws, pst


def test_pest_setup(inputs, pest_ws):
    _, pst = pest_ws
    groups = set(pst.parameter_data.pargp)
    assert {"k1zn", "k1pp", "k2", "vani", "rch", "rivc", "ghbc", "ghbh"} <= groups
    obs = pst.observation_data
    assert (obs.obgnme == "head").sum() == len(inputs.heads_longterm)
    assert {"greater_q", "less_q", "less_res"} <= set(obs.obgnme)
    assert np.isfinite(obs.obsval).all()
    # The prior mean is the uncalibrated model: multipliers start at 1, addends at 0
    pdat = pst.parameter_data
    add = pdat.pargp == "ghbh"
    assert np.allclose(pdat.parval1[~add], 1.0) and np.allclose(pdat.parval1[add], 0.0)


def test_forward_run_matches_base(inputs, pest_ws):
    from gwmodel import calibration as cal

    ws, _ = pest_ws
    res = cal.test_forward_run(ws)
    q = res.loc[res.group == "less_q", "modelled"].iloc[0]
    assert 0.2 * inputs.info["winter_gain_m3d"] < q < inputs.info["winter_gain_m3d"]
    hd = res[res.group == "head"]
    assert np.sqrt((hd.residual**2).mean()) < 10.0


def test_apply_identity_calibration(inputs):
    import pandas as pd

    from gwmodel.calibration import Calibration, apply_calibration

    mult = {"rch": 1.0, "rivc": 1.0, "resc": 1.0, "ghbc": 1.0, "ghbh": 0.0, "ss": 1.0}
    out = apply_calibration(inputs, Calibration(inputs.k, inputs.k33, mult, pd.Series(dtype=float)))
    assert np.array_equal(out.ghb.bhead, inputs.ghb.bhead)
    assert np.array_equal(out.recharge, inputs.recharge)
    assert np.array_equal(out.river.cond, inputs.river.cond)


def test_pest_setup_transient(inputs, tmp_path):
    from gwmodel import calibration as cal

    pst = cal.setup_pest(CFG, inputs, tmp_path, load_settings().mf6, transient=True)
    assert {"sy", "ss", "rch", "welu"} <= set(pst.parameter_data.pargp)
    obs = pst.observation_data
    nz = obs[obs.weight > 0]
    assert {"head", "hdiff", "greater_qm", "less_qm"} <= set(nz.obgnme)
    assert np.isfinite(nz.obsval).all()
    # head changes are relative to each well's mean
    d = cal.transient_targets(CFG, inputs)["hdiff"]
    assert np.allclose(d.groupby("obsname").value.mean(), 0.0)
    # the base run's targets.csv matches the observation list
    import pandas as pd
    t = pd.read_csv(tmp_path / "template" / "targets.csv")
    assert len(t) == len(obs)
