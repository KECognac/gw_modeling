"""Phase 3: data-driven model of a real area of interest.

Two steps, so the (fast) processing can be inspected before building::

    cfg = load_yaml("aoi_lower_poudre.yaml")
    data = fetch_aoi_data(cfg)              # downloads, cached in data/raw/<name>/
    inp = prepare_inputs(cfg, data)         # grid arrays, boundaries, stresses, targets
    sim = build_aoi(cfg, inp, ws, exe)      # steady state (long-term average stresses)
    sim = build_aoi(cfg, inp, ws, exe, transient=True)   # + monthly periods

Layer 1 is the alluvium / weathered zone, and layer 2 the underlying bedrock.
Layer bottoms follow the land surface. The watershed divide is a no-flow
boundary, except optionally a GHB on the flat eastern divide. The main river is RIV, other streams are DRN, and large lakes and
reservoirs are a second RIV package.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import flopy
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy import ndimage

from gwmodel.build import grid as gridlib
from gwmodel.build import packages
from gwmodel.build.simulation import TimeDiscretization, make_simulation, monthly_periods
from gwmodel.data.fetch import AOIData
from gwmodel.process import pumping as pump
from gwmodel.process import recharge as rch
from gwmodel.process import targets as tg
from gwmodel.process.gridding import (
    AOIGrid,
    class_fraction,
    lines_to_cells,
    make_grid,
    point_cells,
    polygons_to_cells,
    raster_to_grid,
)
from gwmodel.process.thickness import thickness_surface, unconsolidated_depths


@dataclass
class AOIInputs:
    grid: AOIGrid
    top: np.ndarray                  # (nrow, ncol) cell-mean land surface (m)
    botm: np.ndarray                 # (nlay, nrow, ncol)
    idomain: np.ndarray              # (nlay, nrow, ncol)
    k: np.ndarray                    # (nlay, nrow, ncol) horizontal K (m/d)
    k33: np.ndarray
    sy: np.ndarray
    ss: float
    alluvium: np.ndarray             # (nrow, ncol) bool
    hand: np.ndarray                 # height above the main river (m)
    river: pd.DataFrame              # main river cells: row, col, stage, cond, rbot, boundname
    drains: pd.DataFrame             # DRN cells: row, col, elev, cond, kind (streams|surface_valley|surface_upland)
    reservoirs: pd.DataFrame         # lake/reservoir cells: row, col, stage, cond, rbot, name
    ghb: pd.DataFrame                # eastern-divide GHB cells: layer, row, col, bhead, cond
    tdis: TimeDiscretization         # transient: spin-up + months
    recharge: np.ndarray             # (nper, nrow, ncol) m/d, matching tdis
    recharge_precip: np.ndarray      # (nper, nrow, ncol) precipitation part only
    evt_rate: np.ndarray             # (nper, nrow, ncol) m/d
    irrigated_fraction: np.ndarray   # (nrow, ncol)
    heads_longterm: gpd.GeoDataFrame  # all-years median heads (steady-state targets)
    heads_recent: gpd.GeoDataFrame    # wells measured in the model period
    head_obs_recent: pd.DataFrame     # individual measurements in the model period
    flows: pd.DataFrame              # daily upstream, downstream, gain (m^3/d)
    gage_points: gpd.GeoDataFrame
    info: dict = field(default_factory=dict)
    wells: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(
        columns=["id", "kind", "layer", "row", "col"]))  # pumping wells
    pumping: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))  # (nper, nwells) m^3/d
    # SFR only: upstream inflow per period (m^3/d), and diversions / returns on the river
    river_inflow: np.ndarray = field(default_factory=lambda: np.zeros(0))
    river_flows: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(
        columns=["wdid", "name", "role", "reach", "dist_km"]))
    river_flow_rates: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))  # (nper, n) m^3/d, >= 0
    # Driller-reported static water levels from DWR well permits, median per cell
    # (one reading per well at completion; a separate, low-weight target group)
    heads_permits: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(
        columns=["layer", "row", "col", "head_median", "n", "x", "y", "obsname"]))

    @property
    def nlay(self) -> int:
        return self.botm.shape[0]


# --- input preparation -------------------------------------------------------

def _mainstem_line(main: gpd.GeoDataFrame):
    """The main river as one LineString oriented upstream -> downstream."""
    merged = shapely.line_merge(shapely.union_all(main.geometry.values))
    if merged.geom_type == "MultiLineString":  # pick the longest piece
        merged = max(merged.geoms, key=lambda g: g.length)
    # NHDPlus pathlength (km to the network outlet) is larger upstream
    first, last = shapely.Point(merged.coords[0]), shapely.Point(merged.coords[-1])
    p0 = main.iloc[main.distance(first).argmin()].pathlength
    p1 = main.iloc[main.distance(last).argmin()].pathlength
    return merged if p0 >= p1 else shapely.reverse(merged)


def _nhd_profile(main: gpd.GeoDataFrame, line, dist_km: np.ndarray) -> np.ndarray:
    """NHDPlus smoothed channel elevation (m) at distances along the merged line.

    Each flowline's ``maxelevsmo`` / ``minelevsmo`` (cm) sit at its upstream /
    downstream end; elevation is linear in between.
    """
    pts = []
    for geom, hi, lo in zip(main.geometry, main.maxelevsmo, main.minelevsmo):
        g = shapely.line_merge(geom) if geom.geom_type.startswith("Multi") else geom
        if g.geom_type != "LineString" or not np.isfinite([hi, lo]).all():
            continue
        a, b = (line.project(shapely.Point(g.coords[i])) / 1000.0 for i in (0, -1))
        pts += [(min(a, b), hi / 100.0), (max(a, b), lo / 100.0)]
    pts = np.array(sorted(pts))
    return np.interp(dist_km, pts[:, 0], pts[:, 1])


def river_stage(dist_km, dem_min, nhd, method: str = "nhd_lidar", window_km: float = 3.0,
                pit_m: float = 2.5):
    """River stage profile (m), never rising downstream.

    ``cummin``: running minimum of the cell-minimum DEM. Simple, but one pit
        (gravel pond, DEM artifact) drags the stage down for the rest of the river.
    ``nhd_lidar``: the NHDPlus smoothed profile shifted onto the lidar DEM by a
        running median (``window_km``) of their difference, then made
        non-increasing by isotonic regression. Cells whose DEM minimum sits more
        than ``pit_m`` below the NHDPlus profile (gravel pits, ponds) are left out
        of the median. Robust to pits, but follows the lidar water surface.
    """
    from scipy.optimize import isotonic_regression

    dist_km, dem_min, nhd = (np.asarray(a, float) for a in (dist_km, dem_min, nhd))
    if method == "cummin":
        return np.minimum.accumulate(dem_min)
    if method != "nhd_lidar":
        raise ValueError(f"unknown stage method {method!r}")
    diff = pd.Series(dem_min - nhd, index=dist_km)
    diff = diff[diff > -pit_m]
    offset = np.array([diff[(diff.index >= d - window_km / 2) & (diff.index <= d + window_km / 2)].median()
                       for d in dist_km])
    offset = pd.Series(offset).interpolate(limit_direction="both").to_numpy()  # windows with only pits
    return isotonic_regression(nhd + offset, increasing=False).x


def _river_cells(cfg, data: AOIData, grid: AOIGrid, dem_min) -> pd.DataFrame:
    s = cfg["streams"]
    rv = s["river"]
    main = data.flowlines[data.flowlines.gnis_name == s["mainstem_name"]]
    main = gpd.clip(main, data.huc)
    cells = lines_to_cells(main, grid, keep=["pathlength"])
    cells = cells[grid.idomain[cells.row, cells.col] == 1]
    df = cells.groupby(["row", "col"], as_index=False).agg(
        length=("length", "sum"), pathlength=("pathlength", "mean"))
    # Order cells by distance along the river from its upstream end
    line = _mainstem_line(main)
    mg = grid.modelgrid
    centers = shapely.points(mg.xcellcenters[df.row, df.col], mg.ycellcenters[df.row, df.col])
    df["dist_km"] = line.project(centers) / 1000.0
    df = df.sort_values("dist_km").reset_index(drop=True)
    df["dem_min"] = dem_min[df.row, df.col]
    df["stage_nhd"] = _nhd_profile(main.to_crs(mg.crs), line, df.dist_km.to_numpy())
    df["stage"] = river_stage(df.dist_km, df.dem_min, df.stage_nhd, rv.get("stage_method", "nhd_lidar"),
                              rv.get("stage_window_km", 3.0),
                              rv.get("stage_pit_m", 2.5))
    df["rbot"] = df.stage - rv["depth"]
    df["cond"] = packages.streambed_conductance(rv["k_bed"], rv["width"], df.length,
                                                rv["bed_thickness"])
    df["rhk"] = float(rv["k_bed"])  # streambed K (SFR); cond above is for RIV

    # Name the reach between the two gages so its flux can be compared to the gage gain.
    # A gage outside the domain projects onto the nearest end of the line.
    g = cfg["observations"]["gages"]
    pts = data.streamflow.drop_duplicates("monitoring_location_id").set_index("monitoring_location_id")
    pts = pts.loc[[g["upstream"], g["downstream"]]].to_crs(mg.crs)
    d_up, d_dn = (line.project(pts.geometry.loc[k]) / 1000.0 for k in (g["upstream"], g["downstream"]))
    df["boundname"] = np.where((df.dist_km >= d_up) & (df.dist_km <= d_dn), "gaged_reach", "other_reach")
    return df


def _drain_cells(cfg, data: AOIData, grid: AOIGrid, dem_min, river) -> pd.DataFrame:
    t = cfg["streams"]["tributaries"]
    names = {"StreamRiver": 460, "ArtificialPath": 558, "CanalDitch": 336, "Connector": 334}
    codes = data.flowlines.ftype.map(names)
    fl = data.flowlines[codes.isin(t["ftypes"]) &
                        (data.flowlines.gnis_name != cfg["streams"]["mainstem_name"])]
    fl = gpd.clip(fl, data.huc)
    cells = lines_to_cells(fl, grid)
    cells = cells[grid.idomain[cells.row, cells.col] == 1]
    df = cells.groupby(["row", "col"], as_index=False).agg(length=("length", "sum"))
    is_river = set(zip(river.row, river.col))
    df = df[[(r, c) not in is_river for r, c in zip(df.row, df.col)]].reset_index(drop=True)
    df["elev"] = dem_min[df.row, df.col] - t["depth_below_dem"]
    df["cond"] = packages.streambed_conductance(t["k_bed"], t["width"], df.length, t["bed_thickness"])
    return df


def _reservoir_cells(cfg, data: AOIData, grid: AOIGrid, dem_min) -> pd.DataFrame:
    r = cfg["streams"].get("reservoirs", {})
    cols = ["row", "col", "area", "name", "stage", "rbot", "cond"]
    if not r.get("enabled"):
        return pd.DataFrame(columns=cols)
    wb = data.waterbodies[data.waterbodies.areasqkm >= r["min_area_km2"]].copy()
    wb = gpd.clip(wb, data.huc)
    wb["name"] = wb.gnis_name.fillna("").replace("", None).fillna("wb" + wb.comid.astype(str))
    cells = polygons_to_cells(wb, grid, keep=["name"])
    cells = cells[(grid.idomain[cells.row, cells.col] == 1) & (cells.area > 0.25 * grid.cell_size**2)]
    # Lidar DEMs record the water surface on lakes: use the median cell minimum as stage
    cells["dem_min"] = dem_min[cells.row, cells.col]
    cells["stage"] = cells.groupby("name").dem_min.transform("median")
    cells["rbot"] = cells.stage - r["depth"]
    cells["cond"] = r["k_bed"] * cells.area / r["bed_thickness"]
    return cells.drop_duplicates(["row", "col"])[cols].reset_index(drop=True)


def _east_boundary_cells(cfg, grid: AOIGrid, top, botm, k, heads: pd.DataFrame) -> pd.DataFrame:
    """GHB cells on the east edge of the domain (layer 1).

    Edge cells are active cells whose east neighbor is inactive, in the eastern half
    of the domain. Head = land surface - median observed depth to water in wells
    within ``search_m`` of those cells.
    """
    from scipy.spatial import cKDTree

    cols = ["layer", "row", "col", "bhead", "cond"]
    e = cfg["streams"].get("east_boundary", {})
    if not e.get("enabled"):
        return pd.DataFrame(columns=cols)
    act = grid.idomain == 1
    east_open = act & ~np.pad(act, 1)[1:-1, 2:]
    mg = grid.modelgrid
    xc, yc = mg.xcellcenters, mg.ycellcenters
    r, c = np.nonzero(east_open & (xc > xc[act].mean()))
    d, _ = cKDTree(np.c_[xc[r, c], yc[r, c]]).query(np.c_[heads.x, heads.y])
    dtw = float(np.median(heads.dtw_median[d < e["search_m"]]))
    bhead = top[r, c] - dtw
    sat = np.maximum(bhead - botm[0][r, c], 1.0)
    cond = k[0][r, c] * grid.cell_size * sat / e["distance_m"]
    df = pd.DataFrame({"layer": 0, "row": r, "col": c, "bhead": bhead, "cond": cond})
    df.attrs["depth_to_water_m"] = dtw
    return df


def _permit_heads(cfg, data, grid, top, botm, l1) -> pd.DataFrame:
    """Static water levels from well permits: one target per cell (median over wells).

    Wells completed below the model bottom (deep Denver Basin bedrock wells) are
    dropped: their levels belong to confined aquifers the model does not include.
    """
    pl = cfg["observations"].get("permit_levels", {})
    permits = getattr(data, "well_permits", None)
    if not pl.get("enabled") or permits is None or "staticWaterLevel" not in permits:
        return AOIInputs.__dataclass_fields__["heads_permits"].default_factory()
    sites, obs = tg.permit_sites_obs(permits.to_crs(grid.modelgrid.crs))
    if pl.get("min_year"):
        obs = obs[obs.time.dt.year >= pl["min_year"]]
    w, _ = tg.head_targets(sites, obs, data.dem, grid, l1, min_count=1)
    model_depth = (top - botm[-1])[w.row, w.col]
    w = w[~(w.well_depth_m > model_depth)]
    out = tg.cell_medians(w)
    out["obsname"] = [f"pm{i}" for i in range(len(out))]
    return out


def _pumping(cfg, data: AOIData, grid: AOIGrid, l1, tdis):
    """Pumping wells in active cells and their rates per stress period (m^3/d)."""
    pc = cfg.get("pumping", {})
    empty = pd.DataFrame(columns=["id", "kind", "layer", "row", "col"])
    if not pc.get("enabled") or data.well_pumping is None:
        return empty, np.zeros((tdis.nper, 0))
    years = range(pd.Timestamp(cfg["period"]["start"]).year, pd.Timestamp(cfg["period"]["end"]).year + 1)
    wells, annual = pump.well_table(data.well_structures, data.well_pumping, data.well_permits, pc, years)
    wells["row"], wells["col"] = point_cells(grid, wells.x, wells.y)
    r, c = wells.row.to_numpy(), wells.col.to_numpy()
    ok = (r >= 0) & (grid.idomain[np.maximum(r, 0), np.maximum(c, 0)] == 1)
    wells = wells[ok].reset_index(drop=True)
    annual = annual.loc[:, wells.id]
    lim = np.asarray(l1)[wells.row, wells.col]
    wells["layer"] = np.where(wells.depth_m.fillna(0) > lim, 1, 0)
    rates = pump.period_rates(annual, tdis.period_start, pc.get("months", [5, 6, 7, 8, 9]))
    return wells, rates


def _river_flows(cfg, data: AOIData, grid: AOIGrid, river: pd.DataFrame, flows: pd.DataFrame, tdis):
    """SFR upstream inflow and DWR diversions / returns per stress period (m^3/d).

    Structures are placed on the reach nearest to their projection on the main river.
    Steady state (period 0) uses the mean over the model period.
    """
    rv = cfg["streams"]["river"]
    empty = (np.zeros(tdis.nper), pd.DataFrame(columns=["wdid", "name", "role", "reach", "dist_km"]),
             np.zeros((tdis.nper, 0)))
    if rv.get("package", "riv") != "sfr":
        return empty
    starts = [pd.Timestamp(t) for t in tdis.period_start[1:]]
    up = flows["upstream"].resample("MS").mean()
    inflow = np.r_[flows["upstream"].mean(), up.reindex(starts).interpolate().bfill().ffill().to_numpy()]
    st, rec = data.river_structures, data.river_records
    if st is None or rec is None or rec.empty:
        return inflow, empty[1], empty[2]

    main = data.flowlines[data.flowlines.gnis_name == cfg["streams"]["mainstem_name"]]
    line = _mainstem_line(gpd.clip(main, data.huc))
    st = st.copy()
    st["dist_km"] = [line.project(g) / 1000.0 for g in st.geometry]
    st = st[(st.dist_km > river.dist_km.min()) & (st.dist_km < river.dist_km.max())]
    st["reach"] = np.searchsorted(river.dist_km.to_numpy(), st.dist_km.to_numpy()).clip(0, len(river) - 1)
    kind = {"diversion": "Diversion", "return": "Release"}
    rows, cols = [], []
    period_days = pd.Series([d.days_in_month for d in starts], index=starts)
    total_days = float(period_days.sum())
    for _, s_ in st.iterrows():
        r = rec[(rec.wdid == s_.wdid) & (rec.kind == kind[s_.role])].set_index("month").m3
        if r.sum() <= 0:
            continue
        monthly = r.reindex(starts).fillna(0.0) / period_days
        cols.append(np.r_[r.reindex(starts).fillna(0.0).sum() / total_days, monthly.to_numpy()])
        rows.append({"wdid": s_.wdid, "name": s_.structureName, "role": s_.role,
                     "reach": int(s_.reach), "dist_km": float(s_.dist_km)})
    if not rows:
        return inflow, empty[1], empty[2]
    table, rates = pd.DataFrame(rows), np.column_stack(cols)

    if rv.get("sfr", {}).get("ungaged_inflow", True):
        # Close the gage water balance: what reaches the downstream gage beyond the
        # upstream flow and recorded diversions / returns (ditch tailwater, reservoir
        # releases, unrecorded effluent). It also contains the groundwater discharge,
        # so routed flows are somewhat high downstream; the effect on stage is small.
        div = rates[:, (table.role == "diversion").to_numpy()].sum(axis=1)
        ret = rates[:, (table.role == "return").to_numpy()].sum(axis=1)
        down = flows["downstream"].resample("MS").mean().reindex(starts).interpolate().bfill().ffill()
        q_down = np.r_[flows["downstream"].mean(), down.to_numpy()]
        resid = np.maximum(q_down - inflow + div - ret, 0.0)
        table = pd.concat([table, pd.DataFrame([{"wdid": "", "name": "ungaged inflow (gage balance)",
                                                 "role": "ungaged", "reach": -1, "dist_km": np.nan}])],
                          ignore_index=True)
        rates = np.column_stack([rates, resid])
    return inflow, table, rates


def _add_sfr(gwf, cfg, inp: AOIInputs, name: str, nper: int):
    """The main river as SFR: routed flow, Manning stage, DWR diversions and returns.

    Diversions go to one extra reach that is not connected to the aquifer
    (cellid NONE) and leaves the model; MF6 limits each diversion to the flow
    available (cprior UPTO).
    """
    rv, sf = cfg["streams"]["river"], cfg["streams"]["river"].get("sfr", {})
    r = inp.river.reset_index(drop=True)
    n = len(r)
    sink = n
    rtp = r.stage.to_numpy() - sf.get("depth_at_flight_m", 0.5)
    dist_m = r.dist_km.to_numpy() * 1000.0
    slope = np.abs(np.gradient(rtp, dist_m)) if n > 1 else np.array([sf.get("min_slope", 1e-4)])
    slope = np.maximum(slope, sf.get("min_slope", 1e-4))

    fl = inp.river_flows
    div = fl[fl.role == "diversion"].reset_index(drop=True)
    div["idv"] = div.groupby("reach").cumcount()
    ndv = div.groupby("reach").size()

    conn = []
    for i in range(n):
        c = [i]
        if i > 0:
            c.append(i - 1)
        if i < n - 1:
            c.append(-(i + 1))
        if i in ndv.index:
            c.append(-sink)
        conn.append(c)
    conn.append([sink] + sorted(int(i) for i in ndv.index))
    pk = []
    for i, row in r.iterrows():
        pk.append([i, (0, int(row.row), int(row.col)), float(max(row.length, 1.0)), float(rv["width"]),
                   float(slope[i]), float(rtp[i]), float(rv["bed_thickness"]), float(row.rhk),
                   float(sf.get("mannings_n", 0.035)), len(conn[i]) - 1, 1.0, int(ndv.get(i, 0)),
                   row.boundname])
    pk.append([sink, "NONE", 1.0, 1.0, 1e-3, 0.0, 1.0, 0.0, 0.035, len(conn[sink]) - 1, 0.0, 0, "diverted"])
    diversions = [[int(d.reach), int(d.idv), sink, "UPTO"] for d in div.itertuples()]

    role = fl.role.to_numpy()
    ret, isdiv, ung = role == "return", role == "diversion", role == "ungaged"
    w = r.length.where(r.boundname == "gaged_reach", 0.0).to_numpy()
    w = w / w.sum() if w.sum() > 0 else w
    perioddata = {}
    for k in range(nper):
        q = inp.river_flow_rates[k] if len(fl) else np.zeros(0)
        inflow = np.zeros(n)  # one INFLOW per reach (MF6 keeps only the last entry)
        inflow[0] += inp.river_inflow[k]
        np.add.at(inflow, fl.reach[ret].to_numpy(int), q[ret])
        if ung.any():  # spread along the gaged reach by length
            inflow += q[ung].sum() * w
        spd = [[int(i), "INFLOW", float(v)] for i, v in enumerate(inflow) if v > 0 or i == 0]
        spd += [[int(d.reach), "DIVERSION", int(d.idv), float(v)]
                for d, v in zip(div.itertuples(), q[isdiv])]
        perioddata[k] = spd

    # Observations: exchange with the aquifer by reach group, diverted total, and
    # flow at every streamgage on the modeled river
    obs = [("gaged_reach_q", "sfr", "gaged_reach"), ("other_reach_q", "sfr", "other_reach"),
           ("diverted", "ext-outflow", (sink,)), ("outflow", "ext-outflow", (n - 1,))]
    mg = inp.grid.modelgrid
    xy = np.c_[mg.xcellcenters[r.row, r.col], mg.ycellcenters[r.row, r.col]]
    for _, g in inp.gage_points.drop_duplicates("monitoring_location_id").iterrows():
        d = np.hypot(xy[:, 0] - g.geometry.x, xy[:, 1] - g.geometry.y)
        if d.min() < 1000.0:
            obs.append((f"flow_{g.monitoring_location_id.replace('-', '_')}", "downstream-flow", (int(d.argmin()),)))
    return flopy.mf6.ModflowGwfsfr(
        gwf, pname="sfr", filename=f"{name}.sfr", nreaches=n + 1, packagedata=pk,
        connectiondata=conn, diversions=diversions, perioddata=perioddata, boundnames=True,
        save_flows=True, observations={f"{name}.sfr.obs.csv": obs},
        # Manning's equation is in m and s; the model runs in m and days
        length_conversion=1.0, time_conversion=86400.0)


def _hand(top, river, idomain):
    """Height above the nearest main-river cell (m)."""
    mask = np.zeros(top.shape, bool)
    stage = np.full(top.shape, np.nan)
    mask[river.row, river.col] = True
    stage[river.row, river.col] = river.stage
    _, (ri, ci) = ndimage.distance_transform_edt(~mask, return_indices=True)
    hand = top - stage[ri, ci]
    return np.where(idomain == 1, hand, np.nan)


def prepare_inputs(cfg: dict, data: AOIData) -> AOIInputs:
    """Turn downloaded data into model-ready arrays and tables."""
    g, p = cfg["grid"], cfg["properties"]
    grid = make_grid(data.huc, g["cell_size"])
    act = grid.idomain
    nrow, ncol = grid.shape

    top = raster_to_grid(data.dem, grid, "mean")
    dem_min = raster_to_grid(data.dem, grid, "min")
    top = np.where(np.isfinite(top), top, np.nanmean(top))
    dem_min = np.where(np.isfinite(dem_min), dem_min, top)

    # Well tables (USGS + DWR, duplicates dropped): head targets and alluvium thickness
    u_sites, u_obs = tg.usgs_sites_obs(data.usgs_gw_sites, data.usgs_gw)
    d_sites, d_obs = tg.dwr_sites_obs(data.dwr_wells, data.dwr_levels)
    sites, obs = tg.merge_duplicate_wells(u_sites.to_crs(d_sites.crs), u_obs, d_sites, d_obs)

    thick = np.asarray(g["layers"]["thickness"], float)
    nlay = len(thick)
    t1 = np.full(grid.shape, thick[0])
    lw = g["layers"].get("layer1_from_wells", {})
    if lw.get("enabled"):
        pts = unconsolidated_depths(sites.to_crs(grid.modelgrid.crs))
        default = float(pts.well_depth_m.median()) if lw.get("default", "median") == "median" \
            else float(lw["default"])
        t1 = thickness_surface(pts.geometry.x, pts.geometry.y, pts.well_depth_m, grid, default,
                               lw.get("neighbors", 8), lw.get("search_m", 4000.0),
                               lw.get("min_m", 5.0), lw.get("max_m", 60.0))
        t1 = np.where(np.isfinite(t1), t1, default)
    botm = np.stack([top - t1 - thick[1:i + 1].sum() for i in range(nlay)])
    idomain = np.broadcast_to(act, (nlay, nrow, ncol)).copy()

    river = _river_cells(cfg, data, grid, dem_min)
    drains = _drain_cells(cfg, data, grid, dem_min, river)
    reservoirs = _reservoir_cells(cfg, data, grid, dem_min)
    hand = _hand(top, river, act)
    alluv = (hand <= p["alluvium_hand_max"]) & (act == 1)
    sd = cfg["streams"].get("surface_drains", {})
    if sd.get("enabled"):
        taken = np.zeros(grid.shape, bool)
        for df in (river, drains, reservoirs):
            taken[df.row.astype(int), df.col.astype(int)] = True
        r, c = np.nonzero((act == 1) & ~taken)
        # Valley seeps and drainage ditches return water to the river; upland
        # seepage runs off to other streams. Keep them apart for flow comparisons.
        kind = np.where(alluv[r, c], "surface_valley", "surface_upland")
        # A land surface below the nearest river stage is a pit or depression (here,
        # mostly gravel pits along the Poudre, lined or ponded near river level), not a
        # place groundwater drains away. Keep drains at least min_hand_m above the
        # river stage, so they can't pull river water through the aquifer.
        elev = top[r, c]
        if sd.get("min_hand_m") is not None:
            elev = elev + np.maximum(0.0, sd["min_hand_m"] - np.nan_to_num(hand[r, c], nan=1e9))
        surf = pd.DataFrame({"row": r, "col": c, "length": 0.0, "elev": elev,
                             "cond": sd["cond_per_area"] * grid.cell_size**2, "kind": kind})
        drains = pd.concat([drains.assign(kind="streams"), surf], ignore_index=True)
    else:
        drains = drains.assign(kind="streams")
    # In steep cells the lowest DEM point (river, drain) can sit below the
    # layer-1 bottom, which follows the cell mean. MF6 needs boundary elevations
    # inside the cell, so deepen layer 1 locally (the stream is incised into
    # it) and keep every layer at least 1 m thick below it.
    for df, col in ((river, "rbot"), (drains, "elev"), (reservoirs, "rbot")):
        if len(df):
            r, c = df.row.to_numpy(), df.col.to_numpy()
            np.minimum.at(botm[0], (r, c), df[col].to_numpy(float) - 1.0)
    for i in range(1, nlay):
        botm[i] = np.minimum(botm[i], botm[i - 1] - 1.0)

    k = np.empty((nlay, nrow, ncol))
    k[0] = np.where(alluv, p["k_alluvium"], p["k_upland"])
    k[1:] = p["k_bedrock"]
    sy = np.empty_like(k)
    sy[0] = np.where(alluv, p["sy_alluvium"], p["sy_upland"])
    sy[1:] = 0.05

    # --- time and stresses ---
    start, end = cfg["period"]["start"], cfg["period"]["end"]
    n_months = len(pd.date_range(start, end, freq="MS"))
    t = cfg.get("time", {})
    tdis = monthly_periods(start, n_months, spinup=True, nstp=t.get("nstp", 1),
                           tsmult=t.get("tsmult", 1.0))
    r = cfg["recharge"]
    daily_r = rch.gridmet_recharge(data.gridmet, r["soil_capacity_mm"], r["pet_factor"])
    monthly_r = rch.to_grid(rch.monthly_mean(daily_r), grid) / 1000.0           # m/d
    monthly_pet = rch.to_grid(rch.monthly_mean(data.gridmet["pet"]), grid) / 1000.0
    precip_r = np.concatenate([monthly_r.mean(axis=0, keepdims=True), monthly_r])
    pet = np.concatenate([monthly_pet.mean(axis=0, keepdims=True), monthly_pet])

    irr = r.get("irrigation", {})
    if irr.get("enabled") and data.nlcd is not None:
        frac = class_fraction(data.nlcd, grid, irr["classes"]) * act
        starts = [None] + list(tdis.period_start[1:])
        irr_r = np.stack(rch.irrigation_rates(frac, irr["rate_mm_per_year"], irr["months"], starts))
    else:
        frac = np.zeros((nrow, ncol))
        irr_r = np.zeros_like(precip_r)
    evt = cfg.get("evt", {})
    evt_rate = pet * evt.get("pet_factor", 1.0)

    # --- targets ---
    # A well is in layer 2 only if it goes this far below the layer-1 bottom (the
    # layer-1 surface is interpolated from these same wells, so about half of the
    # alluvial wells are a little deeper than it)
    l1 = top - botm[0] + g["layers"].get("layer2_min_depth_below_m", 5.0)
    obs = obs[obs.site_id.isin(sites.site_id)]
    heads_lt, _ = tg.head_targets(sites, obs, data.dem, grid, l1, min_count=1)
    heads_lt["obsname"] = [f"lt{i}" for i in range(len(heads_lt))]
    nmin = cfg["observations"].get("head_min_measurements", 3)
    heads_rc, obs_rc = tg.head_targets(sites, obs, data.dem, grid, l1, min_count=nmin,
                                       start=start, end=end)
    heads_rc["obsname"] = [f"rc{i}" for i in range(len(heads_rc))]
    heads_pm = _permit_heads(cfg, data, grid, top, botm, l1)

    ghb = _east_boundary_cells(cfg, grid, top, botm, k, heads_lt)

    wells, pumping = _pumping(cfg, data, grid, l1, tdis)

    gg = cfg["observations"]["gages"]
    flows = tg.gage_flows(data.streamflow, gg["upstream"], gg["downstream"])
    gp = data.streamflow.drop_duplicates("monitoring_location_id").to_crs(grid.modelgrid.crs)
    river_inflow, river_flows, river_flow_rates = _river_flows(cfg, data, grid, river, flows, tdis)

    info = {
        "active_cells_per_layer": int(act.sum()),
        "alluvium_cells": int(alluv.sum()),
        "river_cells": len(river), "stream_drain_cells": int((drains.kind == "streams").sum()),
        "surface_drain_cells": int(drains.kind.str.startswith("surface").sum()), "reservoir_cells": len(reservoirs),
        "east_ghb_cells": len(ghb), "east_ghb_depth_to_water_m": ghb.attrs.get("depth_to_water_m"),
        "mean_precip_recharge_mm_yr": float(precip_r[0][act == 1].mean() * 1000 * 365.25),
        "mean_irrigation_recharge_mm_yr": float(irr_r[0][act == 1].mean() * 1000 * 365.25),
        "layer1_thickness_median_m": float(np.median(t1[act == 1])),
        "pumping_wells_metered": int((wells.kind == "metered").sum()),
        "pumping_wells_unmetered": int((wells.kind == "unmetered").sum()),
        "pumping_metered_m3d": float(pumping[0][(wells.kind == "metered").to_numpy()].sum()) if len(wells) else 0.0,
        "pumping_unmetered_m3d": float(pumping[0][(wells.kind == "unmetered").to_numpy()].sum()) if len(wells) else 0.0,
        "longterm_head_targets": len(heads_lt), "recent_head_wells": len(heads_rc),
        "permit_head_targets": len(heads_pm),
        "winter_gain_m3d": tg.winter_gain(flows),
    }
    return AOIInputs(grid, top, botm, idomain, k, k / p["anisotropy"], sy, p["ss"], alluv, hand,
                     river, drains, reservoirs, ghb, tdis, precip_r + irr_r, precip_r, evt_rate, frac,
                     heads_lt, heads_rc, obs_rc, flows, gp, info, wells, pumping,
                     river_inflow, river_flows, river_flow_rates, heads_pm)


# --- model construction ------------------------------------------------------

def _ext(name: str, arr, binary: bool = True) -> dict:
    """External array input (binary keeps the files small; text is editable by PEST)."""
    if not binary:
        name = name.replace(".bin", ".txt")
    return {"filename": name, "binary": binary, "data": np.asarray(arr, dtype=float), "iprn": -1}


def build_aoi(cfg: dict, inp: AOIInputs, ws: str | Path, exe: str | Path = "mf6",
              transient: bool = False, name: str | None = None, strt=None,
              binary: bool = True, monthly_heads: bool = True):
    """Build (but do not run) the AOI simulation.

    Steady state uses the spin-up stresses (long-term averages). Transient
    runs the spin-up plus every month of the model period. ``strt`` sets
    starting heads (e.g. from a steady run); the default is 2 m below land surface.
    ``binary=False`` writes recharge and ET arrays as text (for PEST templates).
    ``monthly_heads=False`` saves the head file for the spin-up and last period only
    (PEST runs read heads from the OBS file instead).
    """
    name = name or cfg["name"] + ("_tr" if transient else "_ss")
    tdis = inp.tdis if transient else TimeDiscretization(
        [(1.0, 1, 1.0)], [True], [inp.tdis.period_start[0]])
    nper = tdis.nper
    sim, gwf = make_simulation(name, ws, exe, tdis, **cfg.get("solver", {}))
    mg = inp.grid.modelgrid
    nrow, ncol = inp.grid.shape
    gridlib.add_dis(gwf, inp.nlay, nrow, ncol, inp.grid.cell_size, inp.grid.cell_size,
                    inp.top, list(inp.botm), idomain=inp.idomain,
                    xorigin=mg.xoffset, yorigin=mg.yoffset)
    packages.add_npf(gwf, k=list(inp.k), k33=list(inp.k33), icelltype=1)
    if strt is None:
        strt = inp.top - 2.0
    packages.add_ic(gwf, strt=np.broadcast_to(strt, inp.botm.shape).copy())
    if transient:
        packages.add_sto(gwf, ss=inp.ss, sy=list(inp.sy), iconvert=1, steady=tdis.steady)

    cells = lambda df: [(0, int(r), int(c)) for r, c in zip(df.row, df.col)]
    rv = inp.river
    if cfg["streams"]["river"].get("package", "riv") == "sfr":
        _add_sfr(gwf, cfg, inp, name, nper)
    else:
        packages.add_riv(gwf, cells(rv), rv.stage, rv.rbot, rv.cond, boundname=rv.boundname,
                         obs_file=f"{name}.riv.obs.csv")
    dr = inp.drains
    packages.add_drn(gwf, cells(dr), dr.elev, dr.cond, boundname=dr.kind,
                     obs_file=f"{name}.drn.obs.csv")
    if len(inp.reservoirs):
        rs = inp.reservoirs
        packages.add_riv(gwf, cells(rs), rs.stage, rs.rbot, rs.cond, boundname="reservoirs",
                         pname="res", filename=f"{name}.res.riv", obs_file=f"{name}.res.obs.csv")

    if len(inp.ghb):
        g = inp.ghb
        packages.add_ghb(gwf, [(int(a), int(r), int(c)) for a, r, c in zip(g.layer, g.row, g.col)],
                         g.bhead, g.cond, boundname="east_divide", obs_file=f"{name}.ghb.obs.csv")

    for kind in ("metered", "unmetered"):
        sel = (inp.wells.kind == kind).to_numpy()
        if sel.any():
            w = inp.wells[sel]
            cells_w = [(int(a), int(r), int(c)) for a, r, c in zip(w.layer, w.row, w.col)]
            q = inp.pumping[:, sel]
            spd = {k: [[cw, -float(v), kind] for cw, v in zip(cells_w, q[k]) if v > 0] for k in range(nper)}
            spd = {k: (v if v else [[cells_w[0], 0.0, kind]]) for k, v in spd.items()}
            packages.add_wel(gwf, spd, pname=f"wel_{kind[0]}", boundnames=True,
                             filename=f"{name}.wel_{kind[0]}", obs_file=f"{name}.wel_{kind[0]}.obs.csv",
                             obs_name=kind)

    act = inp.idomain[0]
    packages.add_rch(gwf, {k: _ext(f"rch_{k:03d}.bin", inp.recharge[k] * act, binary) for k in range(nper)})
    evt = cfg.get("evt", {})
    if evt.get("enabled"):
        packages.add_evt(gwf, inp.top, evt["extinction_depth"],
                         {k: _ext(f"evt_{k:03d}.bin", inp.evt_rate[k] * act, binary) for k in range(nper)})

    # Transient runs also record the long-term targets: the steady spin-up period
    # (mean stresses) is compared with them in the transient calibration
    heads = [inp.heads_longterm, inp.heads_permits] + ([inp.heads_recent] if transient else [])
    heads = pd.concat([h[["obsname", "layer", "row", "col"]] for h in heads if len(h)])
    pts = {o: (int(lay), int(r), int(c)) for o, lay, r, c in
           zip(heads.obsname, heads.layer, heads.row, heads.col)}
    if pts:
        packages.add_head_obs(gwf, pts, f"{name}.head.obs.csv")
    if transient:
        # Heads every month; cell-by-cell budgets only for the spin-up and last
        # period (each save is ~5 MB). Reach/stream fluxes come from the OBS files.
        # Each MF6 OC period block replaces both save and print settings, so the
        # listing-file budget (cheap text) must be repeated in every block.
        save_all = [("HEAD", "LAST"), ("BUDGET", "LAST")]
        prt = [("BUDGET", "LAST")]
        flopy.mf6.ModflowGwfoc(
            gwf, head_filerecord=f"{name}.hds", budget_filerecord=f"{name}.cbc",
            saverecord={0: save_all, 1: [("HEAD", "LAST")] if monthly_heads else [], nper - 1: save_all},
            printrecord={0: prt, 1: prt, nper - 1: prt})
    else:
        packages.add_oc(gwf, name, every_step=False)
    sim.tdis_info = tdis
    return sim


def discharge_to_river(ws: str | Path, name: str) -> pd.Series:
    """Simulated groundwater discharge to the gaged river reach (m^3/d, + = gaining).

    Sum of the gaged river reach (SFR or RIV) and the valley surface drains (seeps and
    drainage ditches in the alluvial valley, which return water to the river).
    Indexed by MF6 simulation time.
    """
    ws = Path(ws)
    f = ws / f"{name}.sfr.obs.csv"
    riv = pd.read_csv(f if f.exists() else ws / f"{name}.riv.obs.csv").set_index("time")
    q = -riv["GAGED_REACH_Q"]  # SFR and RIV obs: + = river to aquifer
    drn = pd.read_csv(ws / f"{name}.drn.obs.csv").set_index("time")
    if "SURFACE_VALLEY_Q" in drn:
        q = q - drn["SURFACE_VALLEY_Q"]
    return q.rename("discharge_to_river")


def simulated_heads_at(heads_arr: np.ndarray, sites: pd.DataFrame) -> np.ndarray:
    """Simulated head at each site's (layer, row, col) from a (nlay, nrow, ncol) array."""
    return heads_arr[sites.layer.to_numpy(), sites.row.to_numpy(), sites.col.to_numpy()]


def residual_stats(obs, sim) -> dict:
    """Mean error (sim - obs), mean absolute error, RMSE and scaled RMSE (% of the obs range)."""
    res = np.asarray(sim) - np.asarray(obs)
    res = res[np.isfinite(res)]
    rmse = float(np.sqrt(np.mean(res**2)))
    rng = float(np.ptp(np.asarray(obs)[np.isfinite(obs)]))
    return {"n": len(res), "ME": float(res.mean()), "MAE": float(np.abs(res).mean()),
            "RMSE": rmse, "scaled_RMSE_%": 100 * rmse / rng if rng else np.nan}


__all__ = [
    "AOIInputs",
    "build_aoi",
    "point_cells",
    "prepare_inputs",
    "residual_stats",
    "simulated_heads_at",
]
