"""Phase 3 processing functions, tested on small synthetic inputs (no downloads)."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from shapely.geometry import LineString, box

from gwmodel.process.baseflow import eckhardt
from gwmodel.process.gridding import (
    class_fraction,
    lines_to_cells,
    make_grid,
    point_cells,
    raster_to_grid,
)
from gwmodel.process.recharge import irrigation_rates, soil_bucket_recharge


@pytest.fixture
def grid():
    poly = gpd.GeoDataFrame(geometry=[box(1000, 2000, 2000, 3000)], crs="EPSG:26913")
    return make_grid(poly, 250.0)


def raster(values, x0, y0, res):
    ny, nx = values.shape
    x = x0 + res * (np.arange(nx) + 0.5)
    y = y0 + res * (ny - np.arange(ny) - 0.5)  # north-up
    return xr.DataArray(values, coords={"y": y, "x": x}, dims=("y", "x"))


def test_grid_snapping_and_points(grid):
    assert grid.shape == (4, 4)
    assert grid.idomain.sum() == 16
    r, c = point_cells(grid, [1010, 1990, 5000], [2990, 2010, 0])
    assert list(r) == [0, 3, -1] and list(c) == [0, 3, -1]


def test_raster_to_grid(grid):
    # 50 m pixels, 5x5 per cell; value = pixel column index
    vals = np.tile(np.arange(20, dtype=float), (20, 1))
    da = raster(vals, 1000, 2000, 50)
    mean = raster_to_grid(da, grid, "mean")
    np.testing.assert_allclose(mean[0], [2, 7, 12, 17])
    assert raster_to_grid(da, grid, "min")[0, 1] == 5


def test_class_fraction(grid):
    vals = np.full((20, 20), 71.0)
    vals[:, :10] = 82.0  # west half cropland
    frac = class_fraction(raster(vals, 1000, 2000, 50), grid, [81, 82])
    np.testing.assert_allclose(frac[:, :2], 1.0)
    np.testing.assert_allclose(frac[:, 2:], 0.0)


def test_lines_to_cells(grid):
    lines = gpd.GeoDataFrame({"id": [1]}, geometry=[LineString([(1000, 2125), (2000, 2125)])],
                             crs=grid.modelgrid.crs)
    cells = lines_to_cells(lines, grid, keep=["id"])
    assert len(cells) == 4
    assert set(cells.row) == {3}
    assert cells.length.sum() == pytest.approx(1000.0)


def test_soil_bucket_mass_balance():
    rng = np.random.default_rng(0)
    pr = rng.gamma(0.3, 10, size=(730, 3))
    pet = np.full_like(pr, 2.0)
    cap = 50.0
    r = soil_bucket_recharge(pr, pet, cap, s0_fraction=0.5)
    assert (r >= 0).all()
    # in = out + storage change (storage ends between 0 and capacity)
    et_plus_storage_change = pr.sum(0) - r.sum(0)
    assert np.all(et_plus_storage_change >= -cap * 0.5 - 1e-9)
    # no recharge if the bucket never fills
    assert soil_bucket_recharge(np.full((10, 1), 1.0), np.full((10, 1), 5.0), 50).sum() == 0


def test_irrigation_rates():
    frac = np.array([[1.0, 0.5]])
    starts = [None] + list(pd.date_range("2020-01-01", periods=12, freq="MS"))
    rates = irrigation_rates(frac, 365.25, [5, 6, 7, 8, 9], starts)
    annual = sum(r * pd.Period(s, "M").days_in_month for r, s in zip(rates[1:], starts[1:]))
    np.testing.assert_allclose(annual, frac * 0.36525, rtol=1e-3)
    np.testing.assert_allclose(rates[0], frac * 0.001)  # steady: annual average, m/d
    assert rates[1].sum() == 0  # January


def test_eckhardt():
    t = pd.date_range("2020-01-01", periods=200)
    q = pd.Series(10.0, index=t)
    q.iloc[50:55] = 100.0  # storm
    b = eckhardt(q)
    assert (b <= q + 1e-9).all()
    assert b.iloc[52] < 30  # most of the storm is quickflow


def test_river_stage_ignores_pits():
    from gwmodel.models.aoi import river_stage

    km = np.linspace(0, 20, 81)
    nhd = 1500.0 - 2.0 * km + 1.0          # NHDPlus profile, 1 m above the lidar channel
    dem = 1500.0 - 2.0 * km + 0.2 * np.sin(km)
    dem[40:46] -= 15.0                     # a run of gravel pits
    old = river_stage(km, dem, nhd, "cummin")
    new = river_stage(km, dem, nhd, "nhd_lidar", window_km=3.0, pit_m=2.5)
    assert np.all(np.diff(new) <= 1e-9)
    # cummin stays stuck in the pit downstream; the robust stage follows the channel
    assert (dem[46:50] - old[46:50]).min() > 5.0
    assert np.abs(new - (1500.0 - 2.0 * km)).max() < 1.0


def test_thickness_surface(grid):
    from gwmodel.process.thickness import thickness_surface, unconsolidated_depths

    sites = gpd.GeoDataFrame(
        {"source": ["USGS", "USGS", "DWR", "DWR"], "aquifer": ["111ALVM", "211FXHL", "ALLUVIAL", None],
         "well_depth_m": [10.0, 100.0, 20.0, 30.0]},
        geometry=gpd.points_from_xy([0, 0, 0, 0], [0, 0, 0, 0]))
    assert list(unconsolidated_depths(sites).well_depth_m) == [10.0, 20.0]  # bedrock + unknown out

    mg = grid.modelgrid
    act = grid.idomain == 1
    r, c = np.argwhere(act)[0]
    x0, y0 = mg.xcellcenters[r, c], mg.ycellcenters[r, c]
    t = thickness_surface([x0], [y0], [12.0], grid, default=30.0, search_m=200.0)
    assert np.isnan(t[~act]).all()
    assert abs(t[r, c] - 12.0) < 0.5                      # honors the well
    assert abs(np.nanmax(t) - 30.0) < 0.5                  # cells far from wells -> default
    assert np.nanmin(t) >= 5.0


def test_pumping_tables():
    from gwmodel.process.pumping import GPM_TO_M3D, period_rates, well_table

    structures = gpd.GeoDataFrame({"wdid": ["0301", "0302"]}, geometry=gpd.points_from_xy([0, 10], [0, 0]))
    pumping = pd.DataFrame({"wdid": ["0301", "0301"], "year": [2020, 2021], "m3": [365.25e3, 730.5e3]})
    permits = gpd.GeoDataFrame({
        "receipt": ["A", "B", "C", "D"], "associatedUses": ["Irrigation", "Irrigation", "Domestic", "Irrigation"],
        "permitCurrentStatusDescr": ["Well Constructed"] * 4, "dateWellPlugged": [None] * 4,
        "permitCategoryDescr": ["General Purpose"] * 4, "wdid": ["", "0301", "", ""],
        "pumpTestYield": [100.0, 500.0, 500.0, 20.0], "depthTotal": [40.0, 40.0, 40.0, 40.0]},
        geometry=gpd.points_from_xy([1, 2, 3, 4], [0, 0, 0, 0]))
    cfg = {"unmetered": {"enabled": True, "min_yield_gpm": 50, "full_capacity_days": 10}}
    wells, annual = well_table(structures, pumping, permits, cfg, [2020, 2021])
    # metered well 0301 (0302 has no records); permit A only (B is the metered WDID,
    # C is not irrigation, D is too small)
    assert list(wells.kind) == ["metered", "unmetered"]
    assert np.isclose(annual.iloc[0, 1], 100 * GPM_TO_M3D * 10)

    starts = [None] + list(pd.date_range("2020-01-01", "2021-12-01", freq="MS"))
    q = period_rates(annual, starts, [6, 7])
    assert np.isclose(q[0, 0], annual.iloc[:, 0].mean() / 365.25)       # steady: annual mean
    assert q[1:6].sum() == 0 and q[6, 0] > 0                             # only Jun-Jul pump
    jun_jul = q[1:13, 0] * np.array([d.days_in_month for d in starts[1:13]])
    assert np.isclose(jun_jul.sum(), 365.25e3)                           # volume preserved


def test_merge_duplicate_wells():
    from gwmodel.process.targets import merge_duplicate_wells

    pt = lambda x: gpd.points_from_xy([x], [0.0])
    usgs = gpd.GeoDataFrame({"site_id": ["USGS-1"]}, geometry=pt(0.0), crs=26913)
    dwr = gpd.GeoDataFrame({"site_id": ["DWR-9", "DWR-8"]}, geometry=gpd.points_from_xy([10.0, 500.0], [0, 0]),
                           crs=26913)
    t = pd.to_datetime(["2015-01-01", "2015-02-01", "2015-01-01"])
    u_obs = pd.DataFrame({"site_id": ["USGS-1"], "time": t[:1], "dtw_m": [5.0]})
    d_obs = pd.DataFrame({"site_id": ["DWR-9", "DWR-9", "DWR-8"], "time": t, "dtw_m": [5.1, 5.5, 3.0]})
    sites, obs = merge_duplicate_wells(usgs, u_obs, dwr, d_obs)
    # DWR-9 is the USGS well: its record moves to USGS-1, the shared day counts once
    assert sorted(sites.site_id) == ["DWR-8", "USGS-1"]
    assert obs.groupby("site_id").size().to_dict() == {"DWR-8": 1, "USGS-1": 2}


def test_permit_sites_obs():
    from gwmodel.process.targets import permit_sites_obs

    p = gpd.GeoDataFrame({
        "receipt": [1, 2, 3], "permit": ["a", "b", "c"], "staticWaterLevel": [20.0, None, 200.0],
        "depthTotal": [60.0, 50.0, 100.0], "associatedAquifers": ["ALLUVIAL"] * 3,
        "staticWaterLevelDate": ["2001-05-01", None, None], "dateWellCompleted": ["2001-04-01"] * 3},
        geometry=gpd.points_from_xy([0, 1, 2], [0, 0, 0]), crs=26913)
    sites, obs = permit_sites_obs(p)
    # no level, and a level below the well bottom, are dropped
    assert list(sites.site_id) == ["PMT-1"]
    assert obs.dtw_m.iloc[0] == pytest.approx(20 * 0.3048)
