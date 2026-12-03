"""Calibration targets: groundwater heads and stream gains."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd

from gwmodel.process.gridding import AOIGrid, point_cells, sample_raster

FT_TO_M = 0.3048


def head_targets(sites: gpd.GeoDataFrame, obs: pd.DataFrame, dem, grid: AOIGrid,
                 layer1_thickness, min_count: int = 1,
                 start=None, end=None) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    """Head targets from depth-to-water measurements.

    ``sites`` needs ``site_id``, ``well_depth_m`` (may be NaN) and point
    geometry in the grid CRS; ``obs`` needs ``site_id``, ``time`` and ``dtw_m``
    (depth below land surface, m).

    Observed head = 3DEP land elevation at the well - depth to water. Using
    the DEM that also sets the model top keeps observed and simulated heads on
    one datum (NAVD88). Wells deeper than layer 1 are assigned to layer 2;
    wells with unknown depth go in layer 1. ``layer1_thickness`` is a number
    or a (nrow, ncol) array.

    Returns ``(sites, obs)``: one row per well with its cell, layer and median
    head, and one row per measurement with ``head_m``.
    """
    w = sites.drop_duplicates("site_id").copy()
    w["x"], w["y"] = w.geometry.x, w.geometry.y
    w["row"], w["col"] = point_cells(grid, w.x, w.y)
    w = w[w.row >= 0]
    w = w[grid.idomain[w.row, w.col] == 1].copy()
    w["land_m"] = sample_raster(dem, w.x, w.y)
    l1 = np.asarray(layer1_thickness, float)
    l1 = l1[w.row, w.col] if l1.ndim == 2 else l1
    w["layer"] = np.where(w["well_depth_m"].fillna(0) > l1, 1, 0)

    o = obs[obs.site_id.isin(w.site_id) & obs.dtw_m.notna() & (obs.dtw_m >= 0)]
    if start is not None:
        o = o[o.time >= pd.Timestamp(start)]
    if end is not None:
        o = o[o.time <= pd.Timestamp(end)]
    o = o.merge(w[["site_id", "land_m", "row", "col", "layer"]], on="site_id")
    o["head_m"] = o.land_m - o.dtw_m

    stats = o.groupby("site_id").agg(
        n=("head_m", "size"), head_median=("head_m", "median"), dtw_median=("dtw_m", "median"),
        first=("time", "min"), last=("time", "max"))
    w = w.merge(stats, left_on="site_id", right_index=True)
    w = w[w.n >= min_count].reset_index(drop=True)
    w["decade"] = (w["first"].dt.year // 10) * 10
    o = o[o.site_id.isin(w.site_id)].reset_index(drop=True)
    return w, o


def dwr_sites_obs(wells: gpd.GeoDataFrame, levels: pd.DataFrame):
    """Adapt Colorado DWR tables to the ``head_targets`` inputs."""
    s = wells.rename(columns={"wellId": "site_id", "wellName": "name"}).copy()
    s["site_id"] = "DWR-" + s.site_id.astype(str)
    s["well_depth_m"] = pd.to_numeric(s["wellDepth"], errors="coerce") * FT_TO_M
    s["aquifer"] = s.get("aquifers")
    s["source"] = "DWR"
    o = levels.rename(columns={"wellId": "site_id"}).copy()
    o["site_id"] = "DWR-" + o.site_id.astype(str)
    cols = ["site_id", "name", "well_depth_m", "aquifer", "source", "geometry"]
    return s[cols], o[["site_id", "time", "dtw_m"]]


def usgs_sites_obs(sites: gpd.GeoDataFrame, levels: gpd.GeoDataFrame):
    """Adapt USGS monitoring-location and field-measurement tables."""
    s = sites.rename(columns={"monitoring_location_id": "site_id",
                              "monitoring_location_name": "name"}).copy()
    depth = pd.to_numeric(s.get("well_constructed_depth"), errors="coerce")
    s["well_depth_m"] = depth * FT_TO_M
    s["aquifer"] = s.get("aquifer_code")
    s["source"] = "USGS"
    o = levels.rename(columns={"monitoring_location_id": "site_id"})
    return (s[["site_id", "name", "well_depth_m", "aquifer", "source", "geometry"]],
            pd.DataFrame(o[["site_id", "time", "dtw_m"]]))


def permit_sites_obs(permits: gpd.GeoDataFrame):
    """Adapt DWR well permits with a driller-reported static water level.

    One reading per well, taken when the well was completed (``staticWaterLevelDate``,
    else ``dateWellCompleted``). Levels deeper than the well are dropped.
    """
    p = permits[pd.to_numeric(permits.get("staticWaterLevel"), errors="coerce") > 0].copy()
    p["dtw_m"] = p.staticWaterLevel.astype(float) * FT_TO_M
    p["well_depth_m"] = pd.to_numeric(p.depthTotal, errors="coerce") * FT_TO_M
    p = p[~(p.dtw_m > p.well_depth_m)]
    p["site_id"] = "PMT-" + p.receipt.astype(str)
    p["name"] = p.permit.astype(str)
    p["aquifer"] = p.get("associatedAquifers")
    p["source"] = "permit"
    t = pd.to_datetime(p.staticWaterLevelDate, errors="coerce")
    p["time"] = t.fillna(pd.to_datetime(p.dateWellCompleted, errors="coerce")).dt.tz_localize(None)
    p = p.drop_duplicates("site_id")
    return (p[["site_id", "name", "well_depth_m", "aquifer", "source", "geometry"]],
            pd.DataFrame(p[["site_id", "time", "dtw_m"]]))


def cell_medians(w: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """One target per model cell and layer: the median over the wells in it."""
    g = w.groupby(["layer", "row", "col"])
    out = g.agg(head_median=("head_median", "median"), dtw_median=("dtw_median", "median"),
                n=("site_id", "size"), x=("x", "mean"), y=("y", "mean"),
                first=("first", "min"), last=("last", "max")).reset_index()
    return gpd.GeoDataFrame(out, geometry=gpd.points_from_xy(out.x, out.y), crs=w.crs)


def drop_duplicate_wells(primary: gpd.GeoDataFrame, other: gpd.GeoDataFrame,
                         tol_m: float = 30.0) -> gpd.GeoDataFrame:
    """Rows of ``other`` farther than ``tol_m`` from every well in ``primary``.

    Many DWR wells are former USGS wells; this avoids counting a well twice.
    """
    if primary.empty or other.empty:
        return other
    near = gpd.sjoin_nearest(other[["site_id", "geometry"]], primary[["geometry"]],
                             max_distance=tol_m, how="left")
    dup = near.index[near["index_right"].notna()].unique()
    return other.drop(index=dup)


def merge_duplicate_wells(primary: gpd.GeoDataFrame, primary_obs: pd.DataFrame,
                          other: gpd.GeoDataFrame, other_obs: pd.DataFrame, tol_m: float = 30.0):
    """Combine two well tables, merging wells that appear in both.

    A well in ``other`` within ``tol_m`` of a ``primary`` well is the same well
    (many DWR wells are former USGS wells, and DWR often has the longer record,
    e.g. a transducer). Its measurements are kept under the primary site id; a
    day measured by both is counted once. Returns (sites, obs).
    """
    sites = pd.concat([primary, drop_duplicate_wells(primary, other, tol_m)], ignore_index=True)
    obs = other_obs
    if not primary.empty and not other.empty:
        near = gpd.sjoin_nearest(other[["site_id", "geometry"]],
                                 primary[["site_id", "geometry"]].rename(columns={"site_id": "primary_id"}),
                                 max_distance=tol_m, how="inner").drop_duplicates("site_id")
        obs = other_obs.assign(site_id=other_obs.site_id.replace(dict(zip(near.site_id, near.primary_id))))
    obs = pd.concat([primary_obs, obs], ignore_index=True)
    obs = obs.assign(_day=pd.to_datetime(obs.time).dt.normalize()).drop_duplicates(["site_id", "_day"])
    return sites, obs.drop(columns="_day").reset_index(drop=True)


def gage_flows(q: pd.DataFrame, upstream: str, downstream: str) -> pd.DataFrame:
    """Daily flows (m^3/d) at two gages and the gain between them (downstream - upstream)."""
    wide = q.pivot_table(index="time", columns="monitoring_location_id", values="q_m3d")
    df = pd.DataFrame({"upstream": wide[upstream], "downstream": wide[downstream]})
    df["gain"] = df["downstream"] - df["upstream"]
    return df


def winter_gain(flows: pd.DataFrame, months=(11, 12, 1, 2)) -> float:
    """Median daily gain (m^3/d) between the gages in low-diversion winter months.

    Most irrigation ditches are off in winter, so the gain is a rough estimate
    of groundwater discharge to the river (it also includes wastewater and
    other return flows, so it is an upper bound).
    """
    w = flows[flows.index.month.isin(months)]["gain"].dropna()
    return float(w.median())
