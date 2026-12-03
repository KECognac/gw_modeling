"""Download (or load from cache) every dataset an AOI model needs."""

from __future__ import annotations

from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr

from gwmodel.data import climate, dwr, spatial, usgs


@dataclass
class AOIData:
    huc: gpd.GeoDataFrame            # watershed polygon (model CRS)
    dem: xr.DataArray                # 3DEP DEM (model CRS)
    flowlines: gpd.GeoDataFrame      # NHDPlus flowlines (model CRS)
    waterbodies: gpd.GeoDataFrame    # NHDPlus waterbodies (model CRS)
    nlcd: xr.DataArray | None        # land cover classes (model CRS)
    gridmet: xr.Dataset              # daily pr, pet (EPSG:4326 lat/lon grid)
    streamflow: gpd.GeoDataFrame     # USGS daily discharge, all gages in the bbox
    usgs_gw: gpd.GeoDataFrame        # USGS depth-to-water measurements (mostly historical)
    usgs_gw_sites: gpd.GeoDataFrame  # USGS groundwater site metadata (well depth etc., model CRS)
    dwr_wells: gpd.GeoDataFrame      # Colorado DWR water-level wells (model CRS)
    dwr_levels: pd.DataFrame         # DWR measurements, all years
    well_structures: gpd.GeoDataFrame | None = None  # DWR well WDIDs with pumping records (model CRS)
    well_pumping: pd.DataFrame | None = None         # annual recorded pumping per WDID (m^3/yr)
    well_permits: gpd.GeoDataFrame | None = None     # DWR well permits in the AOI (model CRS)
    river_structures: gpd.GeoDataFrame | None = None  # DWR diversions / returns on the main river (model CRS)
    river_records: pd.DataFrame | None = None         # their monthly totals (m^3)


def fetch_aoi_data(cfg: dict, refresh: bool = False, verbose: bool = True) -> AOIData:
    """Fetch all inputs for ``cfg`` (an ``aoi_*.yaml`` dict). Cached under ``data/raw/<name>/``."""
    name, crs = cfg["name"], cfg["aoi"]["crs"]
    start, end = cfg["period"]["start"], cfg["period"]["end"]
    say = print if verbose else (lambda *a: None)

    huc = spatial.get_huc(name, cfg["aoi"]["huc"], refresh)
    huc_m = huc.to_crs(crs)
    buffered = huc_m.buffer(cfg["aoi"]["download_buffer_m"]).to_crs(4326).iloc[0]
    bbox = tuple(gpd.GeoSeries([buffered], crs=4326).total_bounds)
    say(f"AOI: HUC {cfg['aoi']['huc']} ({huc_m.area.iloc[0] / 1e6:.0f} km²)")

    dem = spatial.get_dem(name, buffered, cfg["grid"]["dem_resolution"], crs, refresh)
    say(f"DEM: {dem.shape} cells at {cfg['grid']['dem_resolution']} m")
    flowlines = spatial.get_flowlines(name, buffered, refresh).to_crs(crs)
    waterbodies = spatial.get_waterbodies(name, buffered, refresh).to_crs(crs)
    say(f"NHDPlus: {len(flowlines)} flowlines, {len(waterbodies)} waterbodies")

    nlcd = None
    irr = cfg.get("recharge", {}).get("irrigation", {})
    if irr.get("enabled"):
        buf_gdf = gpd.GeoDataFrame(geometry=[buffered], crs=4326)
        nlcd = spatial.get_nlcd(name, buf_gdf, irr["nlcd_year"], crs, refresh)
        say(f"NLCD {irr['nlcd_year']}: {nlcd.shape}")

    gridmet = climate.get_gridmet(name, buffered, start, end, refresh=refresh)
    say(f"gridMET: {dict(gridmet.sizes)}")

    q = usgs.get_daily_streamflow(name, bbox, start, end, refresh)
    for sid in cfg.get("observations", {}).get("gages", {}).values():
        if sid.startswith("DWR-"):  # state-operated gage
            q = pd.concat([q, dwr.get_streamflow_daily(name, sid[4:], start, end, refresh)],
                          ignore_index=True)
    say(f"Streamflow: {q.monitoring_location_id.nunique()} gages, {len(q)} daily values")
    usgs_gw = usgs.get_gw_levels(name, bbox, refresh)
    usgs_gw_sites = usgs.get_monitoring_locations(name, bbox, "GW", refresh).to_crs(crs)
    say(f"USGS groundwater levels: {usgs_gw.monitoring_location_id.nunique()} wells, "
        f"{len(usgs_gw)} measurements (all years)")

    obs = cfg.get("observations", {})
    c = huc.geometry.iloc[0].centroid
    wells = dwr.get_wells(name, c.y, c.x, obs.get("dwr_search_radius_mi", 25), refresh).to_crs(crs)
    wells = wells[wells.within(huc_m.buffer(cfg["aoi"]["download_buffer_m"]).iloc[0])]
    # All measurements (any year) for wells in the AOI: recent ones are transient
    # targets, older ones feed the long-term (steady-state) head targets.
    levels = dwr.get_measurements(name, wells.wellId, "1900-01-01", refresh)
    recent = levels[levels.time >= pd.Timestamp(start)]
    say(f"DWR: {len(wells)} wells in AOI ({len(levels)} measurements); "
        f"{recent.wellId.nunique()} wells measured since {start[:4]}")

    structures = pumping = permits = None
    pc = cfg.get("pumping", {})
    if pc.get("enabled"):
        area = huc_m.buffer(cfg["aoi"]["download_buffer_m"]).iloc[0]
        structures = dwr.get_well_structures(name, pc["water_districts"], refresh).to_crs(crs)
        structures = structures[structures.within(area) & structures.porStart.notna()]
        pumping = dwr.get_well_pumping(name, structures.wdid, start, end, refresh)
        permits = dwr.get_well_permits(name, pc["counties"], refresh).to_crs(crs)
        permits = permits[permits.within(area)]
        say(f"DWR pumping: {pumping.wdid.nunique()} metered wells, "
            f"{pumping.groupby('year').m3.sum().mean() / 1e6:.1f} Mm³/yr recorded; "
            f"{len(permits)} well permits in AOI")

    rstruct = rrec = None
    sfr = cfg["streams"]["river"].get("sfr", {})
    if cfg["streams"]["river"].get("package", "riv") == "sfr" and sfr.get("diversions", True):
        allst = dwr.get_structures(name, sfr.get("water_districts", [3]), refresh).to_crs(crs)
        main = flowlines[flowlines.gnis_name == cfg["streams"]["mainstem_name"]]
        near = allst.within(main.buffer(sfr.get("structure_search_m", 600)).union_all())
        names = allst.structureName.fillna("").str.upper()
        div = allst.structureType.isin(["DITCH", "PUMP"])
        ret = (allst.structureType == "OTHER") & names.str.contains(sfr.get("return_pattern",
                                                                        "RETURN|SEWER|OUTFALL|WWTP"))
        rstruct = allst[near & (div | ret) & allst.porStart.notna()].copy()
        rstruct["role"] = np.where(div[rstruct.index], "diversion", "return")
        rrec = dwr.get_divrec_monthly(name, rstruct.wdid, start, end, "river", refresh)
        say(f"DWR river structures: {(rstruct.role == 'diversion').sum()} diversions, "
            f"{(rstruct.role == 'return').sum()} returns; {rrec.wdid.nunique()} with monthly records")

    return AOIData(huc_m, dem, flowlines, waterbodies, nlcd, gridmet, q, usgs_gw, usgs_gw_sites,
                   wells, levels, structures, pumping, permits, rstruct, rrec)
